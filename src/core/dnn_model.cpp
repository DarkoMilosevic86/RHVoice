/* Copyright (C) 2026  RHVoice contributors */

/* This program is free software: you can redistribute it and/or modify */
/* it under the terms of the GNU Lesser General Public License as published by */
/* the Free Software Foundation, either version 2.1 of the License, or */
/* (at your option) any later version. */

/* This program is distributed in the hope that it will be useful, */
/* but WITHOUT ANY WARRANTY; without even the implied warranty of */
/* MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the */
/* GNU Lesser General Public License for more details. */

/* You should have received a copy of the GNU Lesser General Public License */
/* along with this program.  If not, see <https://www.gnu.org/licenses/>. */

#include <cmath>
#include <cstring>
#include <fstream>
#include <map>
#include <algorithm>
#include "core/io.hpp"
#include "core/threading.hpp"
#include "core/dnn_model.hpp"
#include "HTS_engine.h"

namespace RHVoice
{
  namespace dnn
  {
    namespace
    {
      const char file_magic[8]={'R','H','V','D','N','N','\0','\1'};
      const char end_magic[4]={'E','N','D','!'};
      // 1: fixed variance table; 2: the acoustic network also predicts log variances.
      const std::uint32_t min_file_version=1;
      const std::uint32_t max_file_version=2;
      const float max_log_variance=30.0f;

      // Upper bounds, to reject corrupt files before allocating memory.
      const std::uint32_t max_dim=1u<<20;
      const std::size_t max_layer_weights=std::size_t(1)<<26;
      const std::uint32_t max_count=1u<<20;

      void read_bytes(std::istream& in, char* buf, std::size_t n)
      {
        if(!in.read(buf, n))
          throw format_error("unexpected end of file");
      }

      std::uint32_t read_u32(std::istream& in)
      {
        unsigned char b[4];
        read_bytes(in, reinterpret_cast<char*>(b), 4);
        return static_cast<std::uint32_t>(b[0])|(static_cast<std::uint32_t>(b[1])<<8)|(static_cast<std::uint32_t>(b[2])<<16)|(static_cast<std::uint32_t>(b[3])<<24);
      }

      std::uint16_t read_u16(std::istream& in)
      {
        unsigned char b[2];
        read_bytes(in, reinterpret_cast<char*>(b), 2);
        return static_cast<std::uint16_t>(b[0]|(b[1]<<8));
      }

      float bits_to_float(std::uint32_t u)
      {
        float f;
        std::memcpy(&f, &u, sizeof(f));
        return f;
      }

      float half_to_float(std::uint16_t h)
      {
        const std::uint32_t sign=static_cast<std::uint32_t>(h&0x8000u)<<16;
        std::uint32_t exp=(h>>10)&0x1fu;
        std::uint32_t mant=h&0x3ffu;
        if(exp==0)
          {
            if(mant==0)
              return bits_to_float(sign);
            // subnormal
            float f=std::ldexp(static_cast<float>(mant), -24);
            return (sign!=0)?-f:f;
          }
        if(exp==31)
          return bits_to_float(sign|0x7f800000u|(mant<<13));
        return bits_to_float(sign|((exp+112)<<23)|(mant<<13));
      }

      void read_floats(std::istream& in, std::vector<float>& out, std::size_t n, bool must_be_finite=true)
      {
        out.resize(n);
        for(std::size_t i=0; i<n; ++i)
          {
            out[i]=bits_to_float(read_u32(in));
            if(must_be_finite && !std::isfinite(out[i]))
              throw format_error("non-finite value");
          }
      }

      std::string read_string(std::istream& in)
      {
        const std::uint16_t n=read_u16(in);
        std::string s(n, '\0');
        if(n>0)
          read_bytes(in, &s[0], n);
        return s;
      }

      std::uint32_t read_dim(std::istream& in, const char* what, std::uint32_t max_value=max_dim)
      {
        const std::uint32_t v=read_u32(in);
        if(v>max_value)
          throw format_error(std::string("value out of range: ")+what);
        return v;
      }

      inline float activate(activation_t a, float x)
      {
        switch(a)
          {
          case activation_tanh:
            return std::tanh(x);
          case activation_relu:
            return (x>0)?x:0;
          case activation_sigmoid:
            return 1.0f/(1.0f+std::exp(-x));
          default:
            return x;
          }
      }

      inline float sigmoid(float x)
      {
        return 1.0f/(1.0f+std::exp(-x));
      }
    }

    bool glob_match(const char* p, const char* s)
    {
      const char* star_p=nullptr;
      const char* star_s=nullptr;
      while(*s)
        {
          if(*p=='*')
            {
              star_p=p++;
              star_s=s;
            }
          else if(*p=='?' || (*p!=0 && *p==*s))
            {
              ++p;
              ++s;
            }
          else if(star_p!=nullptr)
            {
              p=star_p+1;
              s=++star_s;
            }
          else
            return false;
        }
      while(*p=='*')
        ++p;
      return (*p==0);
    }

    bool split_label(const char* label, const std::string& leading, const std::vector<std::string>& suffixes, std::vector<std::string>& values)
    {
      values.clear();
      const std::string lab(label);
      if(lab.compare(0, leading.size(), leading)!=0)
        return false;
      std::size_t pos=leading.size();
      for(std::size_t i=0; i<suffixes.size(); ++i)
        {
          const std::string& suf=suffixes[i];
          if(suf.empty())
            {
              if(i+1==suffixes.size())
                {
                  values.push_back(lab.substr(pos));
                  pos=lab.size();
                }
              else
                values.push_back(std::string());
              continue;
            }
          const std::size_t found=lab.find(suf, pos);
          if(found==std::string::npos)
            return false;
          values.push_back(lab.substr(pos, found-pos));
          pos=found+suf.size();
        }
      return true;
    }

    float numeric_value(const std::string& value)
    {
      if(value.empty())
        return 0;
      std::size_t i=0;
      bool neg=false;
      if(value[0]=='-')
        {
          neg=true;
          i=1;
          if(value.size()==1)
            return 0;
        }
      double v=0;
      for(; i<value.size(); ++i)
        {
          const char c=value[i];
          if(c<'0' || c>'9')
            return 0;
          v=v*10+(c-'0');
        }
      return static_cast<float>(neg?-v:v);
    }

    void network::load(std::istream& in)
    {
      const std::uint32_t input_dim=read_dim(in, "input_dim");
      if(input_dim==0)
        throw format_error("empty network input");
      read_floats(in, in_mean, input_dim);
      read_floats(in, in_scale, input_dim);
      const std::uint32_t num_layers=read_dim(in, "num_layers", 64);
      if(num_layers==0)
        throw format_error("network without layers");
      layers.clear();
      layers.resize(num_layers);
      std::size_t prev=input_dim;
      for(auto& l: layers)
        {
          l.inputs=read_dim(in, "layer inputs");
          l.outputs=read_dim(in, "layer outputs");
          const std::uint32_t act=read_u32(in);
          const std::uint32_t wt=read_u32(in);
          if(l.inputs!=prev || l.outputs==0)
            throw format_error("layer dimensions do not match");
          if(act>activation_sigmoid)
            throw format_error("unknown activation");
          if(wt>weight_int8)
            throw format_error("unknown weight type");
          l.activation=static_cast<activation_t>(act);
          l.weight_type=static_cast<weight_type_t>(wt);
          const std::size_t n=l.inputs*l.outputs;
          if(n>max_layer_weights)
            throw format_error("layer too large");
          switch(l.weight_type)
            {
            case weight_f32:
              read_floats(in, l.weights, n);
              break;
            case weight_f16:
              l.weights.resize(n);
              for(std::size_t i=0; i<n; ++i)
                {
                  l.weights[i]=half_to_float(read_u16(in));
                  if(!std::isfinite(l.weights[i]))
                    throw format_error("non-finite weight");
                }
              break;
            case weight_int8:
              read_floats(in, l.row_scales, l.outputs);
              l.qweights.resize(n);
              read_bytes(in, reinterpret_cast<char*>(l.qweights.data()), n);
              break;
            }
          read_floats(in, l.bias, l.outputs);
          prev=l.outputs;
        }
      const std::uint32_t output_dim=read_dim(in, "output_dim");
      if(output_dim!=prev)
        throw format_error("network output dimension does not match the last layer");
      read_floats(in, out_mean, output_dim);
      read_floats(in, out_std, output_dim);
    }

    std::size_t network::num_parameters() const
    {
      std::size_t n=0;
      for(const auto& l: layers)
        n+=l.inputs*l.outputs+l.outputs;
      return n;
    }

    std::size_t network::memory_size() const
    {
      std::size_t n=(in_mean.size()+in_scale.size()+out_mean.size()+out_std.size())*sizeof(float);
      for(const auto& l: layers)
        n+=(l.weights.size()+l.row_scales.size()+l.bias.size())*sizeof(float)+l.qweights.size();
      return n;
    }

    std::vector<network::layer_info> network::describe() const
    {
      std::vector<layer_info> res;
      for(const auto& l: layers)
        res.push_back(layer_info{l.inputs, l.outputs, l.activation, l.weight_type});
      return res;
    }

    void network::forward(const float* in, float* out, std::vector<float>& buf1, std::vector<float>& buf2) const
    {
      const std::size_t n_in=in_mean.size();
      buf1.resize(n_in);
      for(std::size_t i=0; i<n_in; ++i)
        buf1[i]=(in[i]-in_mean[i])*in_scale[i];
      for(const auto& l: layers)
        {
          buf2.resize(l.outputs);
          const float* x=buf1.data();
          if(l.weight_type==weight_int8)
            {
              for(std::size_t o=0; o<l.outputs; ++o)
                {
                  const std::int8_t* w=&l.qweights[o*l.inputs];
                  float sum=0;
                  for(std::size_t i=0; i<l.inputs; ++i)
                    sum+=w[i]*x[i];
                  buf2[o]=activate(l.activation, sum*l.row_scales[o]+l.bias[o]);
                }
            }
          else
            {
              for(std::size_t o=0; o<l.outputs; ++o)
                {
                  const float* w=&l.weights[o*l.inputs];
                  float sum=0;
                  for(std::size_t i=0; i<l.inputs; ++i)
                    sum+=w[i]*x[i];
                  buf2[o]=activate(l.activation, sum+l.bias[o]);
                }
            }
          buf1.swap(buf2);
        }
      const std::size_t n_out=out_mean.size();
      for(std::size_t i=0; i<n_out; ++i)
        out[i]=buf1[i]*out_std[i]+out_mean[i];
    }

    model::model(const std::string& path)
    {
      std::ifstream in;
      io::open_ifstream(in, path, true);
      char magic[8];
      read_bytes(in, magic, 8);
      if(std::memcmp(magic, file_magic, 8)!=0)
        throw format_error("bad magic");
      version=read_u32(in);
      if(version<min_file_version || version>max_file_version)
        throw format_error("unsupported version");
      n_states=read_dim(in, "num_states", 32);
      const std::uint32_t n_streams=read_dim(in, "num_streams", 16);
      if(n_states==0 || n_streams==0)
        throw format_error("no states or streams");
      streams.resize(n_streams);
      for(auto& s: streams)
        {
          s.vector_length=read_dim(in, "vector_length", 4096);
          s.num_windows=read_dim(in, "num_windows", 16);
          s.is_msd=(read_u32(in)!=0);
          if(s.vector_length==0 || s.num_windows==0)
            throw format_error("empty stream");
        }
      label_leading=read_string(in);
      const std::uint32_t n_fields=read_dim(in, "num_fields", 4096);
      field_suffixes.resize(n_fields);
      for(auto& f: field_suffixes)
        f=read_string(in);
      const std::uint32_t n_questions=read_dim(in, "num_questions", max_count);
      questions.resize(n_questions);
      for(auto& q: questions)
        {
          const std::uint32_t n_patterns=read_dim(in, "num_patterns", max_count);
          q.resize(n_patterns);
          for(auto& p: q)
            p=read_string(in);
        }
      const std::uint32_t n_numeric=read_dim(in, "num_numeric", max_count);
      numeric.resize(n_numeric);
      for(auto& f: numeric)
        {
          f=read_u32(in);
          if(f>=n_fields)
            throw format_error("numeric feature refers to a missing field");
        }
      const std::size_t n_label_features=num_label_features();
      dur_net.load(in);
      if(dur_net.input_size()!=n_label_features)
        throw format_error("duration network input size mismatch");
      if(dur_net.output_size()!=n_states)
        throw format_error("duration network output size mismatch");
      read_floats(in, dur_var, n_states);
      ac_net.load(in);
      if(ac_net.input_size()!=(n_label_features+n_states))
        throw format_error("acoustic network input size mismatch");
      std::size_t offset=0;
      mean_offsets.resize(n_streams);
      for(std::size_t i=0; i<n_streams; ++i)
        {
          mean_offsets[i]=offset;
          offset+=streams[i].mean_size();
        }
      var_row_size=offset;
      msd_offsets.assign(n_streams, -1);
      for(std::size_t i=0; i<n_streams; ++i)
        {
          if(streams[i].is_msd)
            msd_offsets[i]=static_cast<long>(offset++);
        }
      log_var_offset=offset;
      if(predicts_variances())
        offset+=var_row_size;
      if(ac_net.output_size()!=offset)
        throw format_error("acoustic network output size mismatch");
      read_floats(in, variances, n_states*var_row_size);
      for(auto v: variances)
        {
          if(!(v>0))
            throw format_error("variances must be positive");
        }
      char end[4];
      read_bytes(in, end, 4);
      if(std::memcmp(end, end_magic, 4)!=0)
        throw format_error("bad end marker");
      size_on_disk=static_cast<std::size_t>(in.tellg());
      if(in.peek()!=std::char_traits<char>::eof())
        throw format_error("trailing data");
    }

    void model::compute_label_features(const char* label, std::vector<float>& out) const
    {
      out.assign(num_label_features(), 0.0f);
      std::size_t k=0;
      for(const auto& q: questions)
        {
          for(const auto& p: q)
            {
              if(glob_match(p.c_str(), label))
                {
                  out[k]=1;
                  break;
                }
            }
          ++k;
        }
      if(numeric.empty())
        return;
      std::vector<std::string> values;
      if(!split_label(label, label_leading, field_suffixes, values))
        return;
      for(auto f: numeric)
        {
          out[k]=numeric_value(values[f]);
          ++k;
        }
    }

    std::shared_ptr<const model> load_shared_model(const std::string& path)
    {
      static threading::mutex m;
      static std::map<std::string, std::weak_ptr<const model> > cache;
      threading::lock l(m);
      auto it=cache.find(path);
      if(it!=cache.end())
        {
          auto p=it->second.lock();
          if(p)
            return p;
        }
      std::shared_ptr<const model> p=std::make_shared<model>(path);
      cache[path]=p;
      return p;
    }

    namespace
    {
      int get_duration_callback(void* impl, const char* label, double* mean, double* vari)
      {
        try
          {
            return static_cast<runtime*>(impl)->get_duration(label, mean, vari)?1:0;
          }
        catch(...)
          {
            return 0;
          }
      }

      int get_parameter_callback(void* impl, size_t stream, size_t state_index, const char* label, double* mean, double* vari, double* msd)
      {
        try
          {
            return static_cast<runtime*>(impl)->get_parameter(stream, state_index, label, mean, vari, msd)?1:0;
          }
        catch(...)
          {
            return 0;
          }
      }
    }

    runtime::runtime(std::shared_ptr<const model> m):
      mod(m)
    {
      if(!mod)
        throw format_error("no model");
    }

    void runtime::check_compatibility(const _HTS_ModelSet* ms) const
    {
      if(ms->num_voices<1 || ms->stream==nullptr)
        throw format_error("the voice is not loaded");
      if(ms->num_states!=mod->num_states())
        throw format_error("number of states differs from voice.data");
      const auto& streams=mod->get_streams();
      if(ms->num_streams!=streams.size())
        throw format_error("number of streams differs from voice.data");
      for(std::size_t i=0; i<streams.size(); ++i)
        {
          const HTS_Model& m=ms->stream[0][i];
          if(m.vector_length!=streams[i].vector_length)
            throw format_error("vector length differs from voice.data");
          if(m.num_windows!=streams[i].num_windows)
            throw format_error("number of windows differs from voice.data");
          if((m.is_msd?true:false)!=streams[i].is_msd)
            throw format_error("msd flag differs from voice.data");
        }
    }

    void runtime::install(_HTS_ModelSet* ms)
    {
      check_compatibility(ms);
      reset();
      ms->model_override.impl=this;
      ms->model_override.get_duration=&get_duration_callback;
      ms->model_override.get_parameter=&get_parameter_callback;
    }

    void runtime::uninstall(_HTS_ModelSet* ms)
    {
      ms->model_override.impl=nullptr;
      ms->model_override.get_duration=nullptr;
      ms->model_override.get_parameter=nullptr;
    }

    void runtime::reset()
    {
      feat_label.clear();
      label_features.clear();
      ac_label.clear();
      ac_valid=false;
    }

    const std::vector<float>& runtime::get_label_features(const char* label)
    {
      if(label_features.empty() || feat_label!=label)
        {
          feat_label.clear();
          mod->compute_label_features(label, label_features);
          feat_label=label;
        }
      return label_features;
    }

    void runtime::predict_duration(const char* label, std::vector<float>& out)
    {
      const auto& f=get_label_features(label);
      const auto& net=mod->get_duration_network();
      out.resize(net.output_size());
      net.forward(f.data(), out.data(), buf1, buf2);
    }

    void runtime::predict_acoustics(const char* label, std::size_t state, std::vector<float>& out)
    {
      if(state>=mod->num_states())
        throw format_error("state index out of range");
      const auto& f=get_label_features(label);
      input.assign(f.begin(), f.end());
      input.resize(f.size()+mod->num_states(), 0.0f);
      input[f.size()+state]=1;
      const auto& net=mod->get_acoustic_network();
      out.resize(net.output_size());
      net.forward(input.data(), out.data(), buf1, buf2);
    }

    bool runtime::get_duration(const char* label, double* mean, double* vari)
    {
      predict_duration(label, dur_output);
      for(std::size_t i=0; i<mod->num_states(); ++i)
        {
          mean[i]=dur_output[i];
          vari[i]=mod->get_duration_variance(i);
        }
      return true;
    }

    bool runtime::get_parameter(std::size_t stream, std::size_t state_index, const char* label, double* mean, double* vari, double* msd)
    {
      if(state_index<2)
        return false;
      const std::size_t state=state_index-2;
      if(state>=mod->num_states() || stream>=mod->get_streams().size())
        return false;
      if(!(ac_valid && ac_state==state && ac_label==label))
        {
          ac_valid=false;
          predict_acoustics(label, state, ac_output);
          ac_label=label;
          ac_state=state;
          ac_valid=true;
        }
      const auto& info=mod->get_streams()[stream];
      const std::size_t n=info.mean_size();
      const float* m=&ac_output[mod->get_mean_offset(stream)];
      const float* v=mod->get_variance(state, stream);
      if(mod->predicts_variances())
        {
          // The table holds the floors.
          const float* lv=&ac_output[mod->get_log_variance_offset(stream)];
          for(std::size_t i=0; i<n; ++i)
            {
              mean[i]=m[i];
              const double pv=std::exp(static_cast<double>(std::min(lv[i], max_log_variance)));
              vari[i]=(pv>v[i])?pv:v[i];
            }
        }
      else
        {
          for(std::size_t i=0; i<n; ++i)
            {
              mean[i]=m[i];
              vari[i]=v[i];
            }
        }
      if(msd!=nullptr)
        {
          const long k=mod->get_msd_offset(stream);
          *msd=(k>=0)?sigmoid(ac_output[k]):1.0;
        }
      return true;
    }
  }
}
