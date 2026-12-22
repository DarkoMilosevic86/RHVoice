/* Copyright (C) 2026  RHVoice contributors */

/* This program is free software: you can redistribute it and/or modify */
/* it under the terms of the GNU General Public License as published by */
/* the Free Software Foundation, either version 2 of the License, or */
/* (at your option) any later version. */

/* This program is distributed in the hope that it will be useful, */
/* but WITHOUT ANY WARRANTY; without even the implied warranty of */
/* MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the */
/* GNU General Public License for more details. */

/* You should have received a copy of the GNU General Public License */
/* along with this program.  If not, see <https://www.gnu.org/licenses/>. */

/* Developer tool for state-level DNN models (dnn.data). */
/* See doc/dnn-hmm/README.md. */

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include "core/dnn_model.hpp"

using namespace RHVoice;

namespace
{
  const char* activation_name(dnn::activation_t a)
  {
    switch(a)
      {
      case dnn::activation_tanh: return "tanh";
      case dnn::activation_relu: return "relu";
      case dnn::activation_sigmoid: return "sigmoid";
      default: return "linear";
      }
  }

  const char* weight_type_name(dnn::weight_type_t t)
  {
    switch(t)
      {
      case dnn::weight_f16: return "f16";
      case dnn::weight_int8: return "int8";
      default: return "f32";
      }
  }

  void print_network(const char* name, const dnn::network& net)
  {
    std::cout << name << " network: " << net.input_size() << " -> " << net.output_size()
              << ", " << net.num_parameters() << " parameters, "
              << net.memory_size() << " bytes in memory" << std::endl;
    std::size_t i=0;
    for(const auto& l: net.describe())
      std::cout << "  layer " << i++ << ": " << l.inputs << " x " << l.outputs << ", "
                << activation_name(l.activation) << ", " << weight_type_name(l.weight_type) << std::endl;
  }

  int cmd_info(const std::string& model_path)
  {
    dnn::model m(model_path);
    std::cout << "file: " << model_path << " (" << m.file_size() << " bytes)" << std::endl;
    std::cout << "format version: " << m.get_version() << " ("
              << (m.predicts_variances()?"predicted":"fixed") << " variances)" << std::endl;
    std::cout << "states: " << m.num_states() << std::endl;
    std::size_t i=0;
    for(const auto& s: m.get_streams())
      std::cout << "stream " << i++ << ": vector_length=" << s.vector_length
                << " windows=" << s.num_windows << " msd=" << (s.is_msd?1:0) << std::endl;
    std::cout << "questions: " << m.num_questions() << ", numeric features: " << m.num_numeric_features() << std::endl;
    print_network("duration", m.get_duration_network());
    print_network("acoustic", m.get_acoustic_network());
    return 0;
  }

  // Accepts HTS label files ("start end label" or just "label" per line).
  std::vector<std::string> read_labels(const std::string& path)
  {
    std::ifstream in(path.c_str());
    if(!in)
      throw std::runtime_error("Cannot open "+path);
    std::vector<std::string> res;
    std::string line;
    while(std::getline(in, line))
      {
        std::istringstream s(line);
        std::string tok, last;
        while(s >> tok)
          last=tok;
        if(!last.empty())
          res.push_back(last);
      }
    return res;
  }

  void print_vector(const char* name, const std::vector<float>& v)
  {
    std::cout << name;
    for(auto x: v)
      std::cout << ' ' << std::setprecision(6) << x;
    std::cout << std::endl;
  }

  int cmd_run(const std::string& model_path, const std::string& labels_path)
  {
    dnn::runtime r(dnn::load_shared_model(model_path));
    std::vector<float> out;
    for(const auto& lab: read_labels(labels_path))
      {
        std::cout << "label " << lab << std::endl;
        r.predict_duration(lab.c_str(), out);
        print_vector("  dur", out);
        for(std::size_t s=0; s<r.get_model().num_states(); ++s)
          {
            r.predict_acoustics(lab.c_str(), s, out);
            std::ostringstream name;
            name << "  state" << s;
            print_vector(name.str().c_str(), out);
          }
      }
    return 0;
  }

  int cmd_bench(const std::string& model_path, const std::string& labels_path)
  {
    dnn::runtime r(dnn::load_shared_model(model_path));
    const auto labels=read_labels(labels_path);
    if(labels.empty())
      throw std::runtime_error("No labels");
    std::vector<float> out;
    std::size_t count=0;
    const auto start=std::chrono::steady_clock::now();
    double elapsed=0;
    do
      {
        for(const auto& lab: labels)
          {
            r.reset();
            r.predict_duration(lab.c_str(), out);
            for(std::size_t s=0; s<r.get_model().num_states(); ++s)
              r.predict_acoustics(lab.c_str(), s, out);
            ++count;
          }
        elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
      }
    while(elapsed<2.0);
    const double us=elapsed*1e6/count;
    // Speech has about 12 phonemes per second.
    std::cout << "labels processed: " << count << std::endl;
    std::cout << "time per label (features + duration + all states): " << std::setprecision(4) << us << " us" << std::endl;
    std::cout << "estimated CPU load at ~12 labels per second of speech: " << std::setprecision(3) << (us*12/1e4) << " % of one core" << std::endl;
    return 0;
  }

  bool close_enough(double a, double b, double atol, double rtol)
  {
    return std::fabs(a-b)<=atol+rtol*std::fabs(b);
  }

  bool read_values(std::istringstream& s, std::vector<double>& v)
  {
    std::size_t n;
    if(!(s >> n))
      return false;
    v.resize(n);
    for(auto& x: v)
      if(!(s >> x))
        return false;
    return true;
  }

  int cmd_check(const std::string& model_path, const std::string& tv_path, double tol)
  {
    dnn::runtime r(dnn::load_shared_model(model_path));
    std::ifstream in(tv_path.c_str());
    if(!in)
      throw std::runtime_error("Cannot open "+tv_path);
    std::string line;
    if(!std::getline(in, line) || line.compare(0, 20, "RHVDNN-TESTVECTORS 1")!=0)
      throw std::runtime_error("Not a test vector file");
    std::string label;
    std::vector<float> feats, out;
    std::vector<double> expected;
    std::size_t n_labels=0, n_values=0, n_errors=0;
    double max_err=0;
    auto compare=[&](const char* what, const std::vector<float>& got, double atol, double rtol)
      {
        if(got.size()!=expected.size())
          {
            std::cerr << "size mismatch (" << what << ") for " << label << std::endl;
            ++n_errors;
            return;
          }
        for(std::size_t i=0; i<got.size(); ++i)
          {
            ++n_values;
            const double e=std::fabs(got[i]-expected[i]);
            if(e>max_err)
              max_err=e;
            if(!close_enough(got[i], expected[i], atol, rtol))
              {
                if(n_errors<20)
                  std::cerr << what << "[" << i << "]: got " << got[i] << ", expected " << expected[i] << " (" << label << ")" << std::endl;
                ++n_errors;
              }
          }
      };
    while(std::getline(in, line))
      {
        std::istringstream s(line);
        std::string tag;
        if(!(s >> tag))
          continue;
        if(tag=="label")
          {
            s >> label;
            r.reset();
            ++n_labels;
          }
        else if(tag=="features")
          {
            if(!read_values(s, expected))
              throw std::runtime_error("Bad line: "+line);
            r.get_model().compute_label_features(label.c_str(), feats);
            compare("features", feats, 0, 0);
          }
        else if(tag=="dur")
          {
            if(!read_values(s, expected))
              throw std::runtime_error("Bad line: "+line);
            r.predict_duration(label.c_str(), out);
            compare("dur", out, tol, tol);
          }
        else if(tag=="ac")
          {
            std::size_t state;
            if(!(s >> state) || !read_values(s, expected))
              throw std::runtime_error("Bad line: "+line);
            r.predict_acoustics(label.c_str(), state, out);
            compare("ac", out, tol, tol);
          }
        else if(tag=="var")
          {
            // The variances the engine passes to HTS, all streams in a row.
            std::size_t state;
            if(!(s >> state) || !read_values(s, expected))
              throw std::runtime_error("Bad line: "+line);
            out.clear();
            std::vector<double> mean, vari;
            double msd;
            const auto& streams=r.get_model().get_streams();
            for(std::size_t k=0; k<streams.size(); ++k)
              {
                mean.resize(streams[k].mean_size());
                vari.resize(streams[k].mean_size());
                if(!r.get_parameter(k, state+2, label.c_str(), mean.data(), vari.data(), &msd))
                  throw std::runtime_error("get_parameter failed");
                for(auto v: vari)
                  out.push_back(static_cast<float>(v));
              }
            compare("var", out, tol, tol);
          }
        else
          throw std::runtime_error("Unknown tag: "+tag);
      }
    std::cout << "labels: " << n_labels << ", values: " << n_values
              << ", max abs difference: " << max_err << ", errors: " << n_errors << std::endl;
    if(n_labels==0 || n_errors>0)
      {
        std::cout << "FAILED" << std::endl;
        return 1;
      }
    std::cout << "OK" << std::endl;
    return 0;
  }

  void usage()
  {
    std::cerr << "Usage:\n"
              << "  RHVoice-dnn-tool info <dnn.data>\n"
              << "  RHVoice-dnn-tool run <dnn.data> <labels.lab>\n"
              << "  RHVoice-dnn-tool bench <dnn.data> <labels.lab>\n"
              << "  RHVoice-dnn-tool check <dnn.data> <testvectors.txt> [tolerance=1e-3]\n";
  }
}

int main(int argc, const char* argv[])
{
  try
    {
      if(argc<3)
        {
          usage();
          return 2;
        }
      const std::string cmd(argv[1]);
      if(cmd=="info" && argc==3)
        return cmd_info(argv[2]);
      if(cmd=="run" && argc==4)
        return cmd_run(argv[2], argv[3]);
      if(cmd=="bench" && argc==4)
        return cmd_bench(argv[2], argv[3]);
      if(cmd=="check" && (argc==4 || argc==5))
        return cmd_check(argv[2], argv[3], (argc==5)?std::atof(argv[4]):1e-3);
      usage();
      return 2;
    }
  catch(const std::exception& e)
    {
      std::cerr << "Error: " << e.what() << std::endl;
      return 1;
    }
}
