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

/* State-level DNN acoustic model, replacing the decision trees of an */
/* HTS voice. See doc/dnn-hmm/README.md for the file format. */

#ifndef RHVOICE_DNN_MODEL_HPP
#define RHVOICE_DNN_MODEL_HPP

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include <istream>
#include "exception.hpp"

struct _HTS_ModelSet;

namespace RHVoice
{
  namespace dnn
  {
    class format_error: public exception
    {
    public:
      explicit format_error(const std::string& msg):
        exception("DNN model: "+msg)
      {
      }
    };

    enum activation_t: std::uint32_t
      {
        activation_linear=0,
        activation_tanh=1,
        activation_relu=2,
        activation_sigmoid=3
      };

    enum weight_type_t: std::uint32_t
      {
        weight_f32=0,
        weight_f16=1,
        weight_int8=2
      };

    struct stream_info
    {
      std::uint32_t vector_length{0};
      std::uint32_t num_windows{0};
      bool is_msd{false};

      std::size_t mean_size() const
      {
        return static_cast<std::size_t>(vector_length)*num_windows;
      }
    };

    // Glob matching with '*' and '?', over the whole string.
    bool glob_match(const char* pattern, const char* str);

    // Splits a full-context label into field values: the label must start
    // with leading, then each value is followed by its suffix (in order).
    // An empty suffix of the last field means "until the end of the label".
    // Returns false if the label does not follow the format.
    bool split_label(const char* label, const std::string& leading, const std::vector<std::string>& suffixes, std::vector<std::string>& values);

    // Parses a field value as a (possibly negative) integer; anything else gives 0.
    float numeric_value(const std::string& value);

    class network
    {
    public:
      void load(std::istream& in);

      std::size_t input_size() const
      {
        return in_mean.size();
      }

      std::size_t output_size() const
      {
        return out_mean.size();
      }

      std::size_t num_parameters() const;
      std::size_t memory_size() const;

      struct layer_info
      {
        std::size_t inputs, outputs;
        activation_t activation;
        weight_type_t weight_type;
      };

      std::vector<layer_info> describe() const;

      // in: input_size() raw features; out: output_size() denormalized values.
      // buf1 and buf2 are scratch buffers owned by the caller.
      void forward(const float* in, float* out, std::vector<float>& buf1, std::vector<float>& buf2) const;

    private:
      struct layer
      {
        std::size_t inputs{0}, outputs{0};
        activation_t activation{activation_linear};
        weight_type_t weight_type{weight_f32};
        std::vector<float> weights;       // f32 and f16 (converted on load)
        std::vector<std::int8_t> qweights; // int8
        std::vector<float> row_scales;    // int8
        std::vector<float> bias;
      };

      std::vector<float> in_mean, in_scale;
      std::vector<layer> layers;
      std::vector<float> out_mean, out_std;
    };

    class model
    {
    public:
      explicit model(const std::string& path);

      std::size_t num_states() const
      {
        return n_states;
      }

      const std::vector<stream_info>& get_streams() const
      {
        return streams;
      }

      // Number of label features (questions + numeric), without the state one-hot.
      std::size_t num_label_features() const
      {
        return questions.size()+numeric.size();
      }

      std::size_t num_questions() const
      {
        return questions.size();
      }

      std::size_t num_numeric_features() const
      {
        return numeric.size();
      }

      const network& get_duration_network() const
      {
        return dur_net;
      }

      const network& get_acoustic_network() const
      {
        return ac_net;
      }

      // out receives num_label_features() values.
      void compute_label_features(const char* label, std::vector<float>& out) const;

      // Offsets of the stream means and msd logits in the acoustic network output.
      std::size_t get_mean_offset(std::size_t stream) const
      {
        return mean_offsets.at(stream);
      }

      // Returns -1 for non-msd streams.
      long get_msd_offset(std::size_t stream) const
      {
        return msd_offsets.at(stream);
      }

      std::uint32_t get_version() const
      {
        return version;
      }

      // Version 2: the acoustic network predicts log variances,
      // and get_variance returns their floors.
      bool predicts_variances() const
      {
        return version>=2;
      }

      std::size_t get_log_variance_offset(std::size_t stream) const
      {
        return log_var_offset+mean_offsets.at(stream);
      }

      // Variance (version 1) or variance floor (version 2) for a state (0-based) and a stream.
      const float* get_variance(std::size_t state, std::size_t stream) const
      {
        return &variances[state*var_row_size+mean_offsets.at(stream)];
      }

      float get_duration_variance(std::size_t state) const
      {
        return dur_var.at(state);
      }

      std::size_t file_size() const
      {
        return size_on_disk;
      }

    private:
      std::uint32_t version{0};
      std::size_t n_states{0};
      std::vector<stream_info> streams;
      std::string label_leading;
      std::vector<std::string> field_suffixes;
      std::vector<std::vector<std::string> > questions;
      std::vector<std::uint32_t> numeric;
      network dur_net;
      std::vector<float> dur_var;
      network ac_net;
      std::vector<std::size_t> mean_offsets;
      std::vector<long> msd_offsets;
      std::size_t var_row_size{0};
      std::size_t log_var_offset{0};
      std::vector<float> variances;
      std::size_t size_on_disk{0};
    };

    // Loads a model, sharing one read-only copy between all engine
    // instances that use the same file.
    std::shared_ptr<const model> load_shared_model(const std::string& path);

    // Per-engine-instance state: scratch buffers and caches.
    // Not thread-safe; every HTS engine instance owns its own runtime.
    class runtime
    {
    public:
      explicit runtime(std::shared_ptr<const model> m);

      const model& get_model() const
      {
        return *mod;
      }

      // Throws format_error if the model does not match the voice.
      void check_compatibility(const _HTS_ModelSet* ms) const;

      void install(_HTS_ModelSet* ms);
      static void uninstall(_HTS_ModelSet* ms);

      // Must be called before every new sequence of labels.
      void reset();

      bool get_duration(const char* label, double* mean, double* vari);
      bool get_parameter(std::size_t stream, std::size_t state_index, const char* label, double* mean, double* vari, double* msd);

      // Raw network outputs, for tools and tests.
      void predict_duration(const char* label, std::vector<float>& out);
      void predict_acoustics(const char* label, std::size_t state, std::vector<float>& out);

    private:
      const std::vector<float>& get_label_features(const char* label);

      std::shared_ptr<const model> mod;
      std::string feat_label;
      std::vector<float> label_features;
      std::vector<float> input;
      std::string ac_label;
      std::size_t ac_state{0};
      bool ac_valid{false};
      std::vector<float> ac_output;
      std::vector<float> dur_output;
      std::vector<float> buf1, buf2;
    };
  }
}
#endif
