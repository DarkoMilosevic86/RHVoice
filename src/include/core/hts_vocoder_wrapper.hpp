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

#ifndef RHVOICE_HTS_VOCODER_WRAPPER_HPP
#define RHVOICE_HTS_VOCODER_WRAPPER_HPP

#include <memory>
#include <vector>
#include <queue>
#include "pitch.hpp"

struct _HTS_Vocoder;
struct _HTS_Engine;

namespace RHVoice
{
  class hts_vocoder_wrapper
  {
  public:
    hts_vocoder_wrapper();
    hts_vocoder_wrapper(hts_vocoder_wrapper&)=delete;
    hts_vocoder_wrapper& operator=(hts_vocoder_wrapper&)=delete;
    ~hts_vocoder_wrapper();
    void init(_HTS_Engine*, pitch::editor*, double);
    void clear();
    // Restores a part of the movement of the spectrum lost by the averaging in the decision
    // trees (muffled voice): the distance of every coefficient from its mean is multiplied.
    // amount: 0 (off, the output is not changed) .. 1. Kept by clear().
    void set_clarity(_HTS_Engine* e, double amount, double beta);
    // Keeps the synthesis filter stable, see correct_spectrum. Off by default. Kept by clear().
    void set_stability_check(_HTS_Engine* e, double beta);
    void synth(std::size_t i, std::size_t n);
    void finish();

  private:

    void do_synth();
    void correct_spectrum(std::vector<double>& spec) const;
    double filter_exponent(const std::vector<double>& spec) const;

    struct frame_t
    {
      std::size_t index{0};
      bool voiced{false};
      double lf0{0};
      std::vector<double> spec, bap;
    };

    std::unique_ptr<_HTS_Vocoder> vocoder;
    _HTS_Engine* engine;
    pitch::editor* pitch_editor;
    std::size_t count{0};
    std::queue<frame_t> fq;
    double pitch_shift{0};
    std::vector<double> spec_mean, spec_gain;
    double spec_shift{0};
    std::vector<double> check_cos, check_sin; // points x coefficients; empty: no check
    double check_alpha{0}, check_beta{0};
  };
}
#endif
