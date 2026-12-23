/* Copyright (C) 2022  Olga Yakovleva <olga@rhvoice.org> */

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

#include <algorithm>
#include <cmath>
#include <utility>
#include <iostream>
#include "core/hts_vocoder_wrapper.hpp"
#include "HTS_hidden.h"

namespace RHVoice
{
  namespace
  {
    // The Pade approximation of order 5 (PADEORDER) is stable up to about 6.
    const double max_filter_exponent=5.5;
  }

  hts_vocoder_wrapper::hts_vocoder_wrapper()
  {}

  void hts_vocoder_wrapper::init(_HTS_Engine* e, pitch::editor* ed, double psh)
  {
    vocoder.reset(new _HTS_Vocoder);
    engine=e;
    pitch_editor=ed;
    pitch_shift=psh;
    HTS_Vocoder_initialize(vocoder.get(),
                           HTS_ModelSet_get_vector_length(&engine->ms, 0) - 1,
                           0,
                           0,
                           HTS_Engine_get_sampling_frequency(engine),
                           HTS_Engine_get_fperiod(engine));
}

  void hts_vocoder_wrapper::set_clarity(_HTS_Engine* e, double amount, double beta)
  {
    spec_mean.clear();
    spec_gain.clear();
    if(amount<=0)
      return;
    const auto& model=e->ms.stream[0][0];
    const std::size_t n=model.vector_length;
    if(n<3)
      return;
    spec_mean.assign(n, 0);
    std::size_t count_pdfs=0;
    for(std::size_t t=2; t<model.ntree+2; ++t)
      for(std::size_t p=1; p<=model.npdf[t]; ++p, ++count_pdfs)
        for(std::size_t i=0; i<n; ++i)
          spec_mean[i]+=model.pdf[t][p][i];
    if(count_pdfs==0)
      {
        spec_mean.clear();
        return;
      }
    spec_gain.assign(n, 1);
    for(std::size_t i=0; i<n; ++i)
      {
        spec_mean[i]/=count_pdfs;
        if(i<2)
          continue;
        // Measured on a voice built from trees: about 20 % of the movement is lost in the
        // low coefficients and about 40 % in the upper half. The postfilter (beta) already
        // restores the same part everywhere, which is enough for the low ones.
        const double x=std::min(1.0, 2.0*i/(n-1));
        const double g=(1.15+0.55*x)/(1+std::max(beta, 0.0));
        spec_gain[i]=1+amount*(std::max(g, 1.0)-1);
      }
    // A sharper spectrum is also louder (measured: 0.8 dB); keep the loudness, so that the
    // loudest sounds are not clipped. The gain of c0 is 1, so this only shifts it.
    spec_shift=-0.1*amount;
  }

  void hts_vocoder_wrapper::set_stability_check(_HTS_Engine* e, double beta)
  {
    const std::size_t n=e->ms.stream[0][0].vector_length;
    check_alpha=e->condition.alpha;
    check_beta=std::max(beta, 0.0);
    check_cos.clear();
    check_sin.clear();
    if(n<3)
      return;
    const std::size_t points=33;
    const double pi=3.14159265358979323846;
    for(std::size_t p=0; p<points; ++p)
      {
        // a point on the warped frequency axis, and the gain of the first section there
        const double w=pi*p/(points-1);
        const double omega=w-2*std::atan2(check_alpha*std::sin(w), 1+check_alpha*std::cos(w));
        const double g=(1-check_alpha*check_alpha)/std::sqrt(1-2*check_alpha*std::cos(omega)+check_alpha*check_alpha);
        for(std::size_t k=0; k<n; ++k)
          {
            check_cos.push_back(k<2?0:g*std::cos(w*k));
            check_sin.push_back(k<2?0:g*std::sin(w*k));
          }
      }
  }

  // The synthesis filter computes exp(F) with a Pade approximation, which is only stable
  // while |F| is small. This is the maximum of |F| over the frequencies, for the second
  // stage of the filter (the coefficients from 2), after the postfilter.
  double hts_vocoder_wrapper::filter_exponent(const std::vector<double>& spec) const
  {
    const std::size_t n=spec.size();
    double b[256];
    if(n<3 || n>256 || check_cos.size()%n!=0)
      return 0;
    b[n-1]=spec[n-1];
    for(std::size_t k=n-1; k-->0;)
      b[k]=spec[k]-check_alpha*b[k+1];
    double result=0;
    for(std::size_t p=0; p<check_cos.size(); p+=n)
      {
        double re=0, im=0;
        for(std::size_t k=2; k<n; ++k)
          {
            re+=b[k]*check_cos[p+k];
            im+=b[k]*check_sin[p+k];
          }
        result=std::max(result, re*re+im*im);
      }
    return (1+check_beta)*std::sqrt(result);
  }

  void hts_vocoder_wrapper::correct_spectrum(std::vector<double>& spec) const
  {
    const std::size_t n=spec.size();
    const std::vector<double> original(spec);
    const bool sharpen=(spec_gain.size()==n);
    if(sharpen)
      {
        for(std::size_t k=0; k<n; ++k)
          spec[k]=spec_mean[k]+(spec[k]-spec_mean[k])*spec_gain[k];
        spec[0]+=spec_shift;
      }
    if(check_cos.empty())
      return;
    const double e=filter_exponent(spec);
    if(e<=max_filter_exponent)
      return;
    if(sharpen)
      {
        // take back as much of the correction as needed, at most all of it
        const double e0=filter_exponent(original);
        const double part=(e0>=max_filter_exponent)?0:(max_filter_exponent-e0)/(e-e0);
        for(std::size_t k=1; k<n; ++k)
          spec[k]=original[k]+(spec[k]-original[k])*part;
      }
    else
      {
        for(std::size_t k=2; k<n; ++k)
          spec[k]*=max_filter_exponent/e;
      }
  }

  void hts_vocoder_wrapper::clear()
  {
    if(vocoder==nullptr)
      return;
    HTS_Vocoder_clear(vocoder.get());
    vocoder.reset();
    engine=nullptr;
    pitch_editor=nullptr;
    count=0;
    pitch_shift=0;
    while(!fq.empty())
      fq.pop();
  }

  hts_vocoder_wrapper::~hts_vocoder_wrapper()
  {
    clear();
  }

  void hts_vocoder_wrapper::synth(std::size_t i, std::size_t n)
  {
    auto* pss=&engine->pss;
    const auto nspec=HTS_PStreamSet_get_vector_length(pss, 0);
    const auto nbap=HTS_PStreamSet_get_vector_length(pss, 2);
    std::size_t l=0;
    for(std::size_t j=0; j<i; ++j)
      {
        if(HTS_PStreamSet_get_msd_flag(pss, 1, j) == TRUE)
          ++l;
      }
    const auto m=i+n;
    for(auto j=i; j<m; ++j)
      {
        frame_t f;
        f.index=count;
        auto spec=HTS_PStreamSet_get_parameter_vector(pss, 0, j);
        f.spec.assign(spec, spec+nspec);
        correct_spectrum(f.spec);
        f.lf0=HTS_NODATA;
        if(HTS_PStreamSet_get_msd_flag(pss, 1, j) == TRUE)
          {
            f.voiced=true;
            f.lf0=HTS_PStreamSet_get_parameter(pss, 1, l, 0);
            ++l;
          }
        if(pitch_editor->has_work())
          {
            if(f.voiced)
              pitch_editor->append(f.lf0);
            else
              pitch_editor->append();
          }
        auto bap=HTS_PStreamSet_get_parameter_vector(pss, 2, j);
        f.bap.assign(bap, bap+nbap);
        for(auto& v: f.bap)
          {
            if(v>0)
              v=0;
            v=std::pow(10.0, v/10.0);
            if(v>1)
              v=1;    
          }
        fq.push(std::move(f));
        ++count;
      }
    do_synth();
  }

  void hts_vocoder_wrapper::finish()
  {
    pitch_editor->finish();
    do_synth();
  }

  void hts_vocoder_wrapper::do_synth()
  {
    const auto nspec=HTS_PStreamSet_get_vector_length(&engine->pss, 0);
    while(!fq.empty())
      {
        if(engine->condition.stop)
          return;
        auto& f=fq.front();
        auto lf0=f.lf0;
        if(pitch_editor->has_work() && f.voiced)
          {
            if(!pitch_editor->has_result(f.index))
              return;
            lf0=pitch_editor->get_result(f.index);
          }
        if(f.voiced)
          lf0+=pitch_shift;
        HTS_Vocoder_synthesize(vocoder.get(),
                               nspec - 1,
                               lf0,
                               f.spec.data(),
                               f.bap.data(),
                               &engine->bpf,
                               engine->condition.alpha,
                               engine->condition.beta,
                               engine->condition.volume,
                               nullptr,
                               &engine->audio);
        fq.pop();
      }
  }
}
