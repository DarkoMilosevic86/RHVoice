#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Copyright (C) 2026  RHVoice contributors

# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 2 of the License, or
# (at your option) any later version.

# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.

# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""Reader, writer and reference implementation of RHVoice state-level DNN
models (dnn.data). The C++ counterpart is src/core/dnn_model.cpp; both must
compute the same features and outputs. See doc/dnn-hmm/README.md.

Requires: Python 3.6+, numpy.
"""

import argparse
import re
import struct
import sys
import xml.etree.ElementTree as ET

import numpy as np

FILE_MAGIC = b"RHVDNN\x00\x01"
END_MAGIC = b"END!"
FILE_VERSION = 2          # written by default
SUPPORTED_VERSIONS = (1, 2)
# Version 1: the acoustic network predicts means and msd logits; the variances are a
#            fixed table per state.
# Version 2: the acoustic network also predicts the log variance of every mean
#            (after the msd logits); the table holds the variance floors.
MAX_LOG_VARIANCE = 30.0

ACT_LINEAR, ACT_TANH, ACT_RELU, ACT_SIGMOID = 0, 1, 2, 3
ACT_NAMES = {"linear": ACT_LINEAR, "tanh": ACT_TANH, "relu": ACT_RELU, "sigmoid": ACT_SIGMOID}
W_F32, W_F16, W_INT8 = 0, 1, 2
WEIGHT_TYPES = {"f32": W_F32, "f16": W_F16, "int8": W_INT8}


# ---------------------------------------------------------------- features

def glob_match(pattern, s):
    """Same algorithm as RHVoice::dnn::glob_match ('*' and '?' only)."""
    p = 0
    i = 0
    star_p = -1
    star_s = -1
    np_ = len(pattern)
    ns = len(s)
    while i < ns:
        if p < np_ and pattern[p] == "*":
            star_p = p
            p += 1
            star_s = i
        elif p < np_ and (pattern[p] == "?" or pattern[p] == s[i]):
            p += 1
            i += 1
        elif star_p >= 0:
            p = star_p + 1
            star_s += 1
            i = star_s
        else:
            return False
    while p < np_ and pattern[p] == "*":
        p += 1
    return p == np_


def split_label(label, leading, suffixes):
    """Same algorithm as RHVoice::dnn::split_label. Returns None on failure."""
    if not label.startswith(leading):
        return None
    pos = len(leading)
    values = []
    for i, suf in enumerate(suffixes):
        if not suf:
            if i + 1 == len(suffixes):
                values.append(label[pos:])
                pos = len(label)
            else:
                values.append("")
            continue
        found = label.find(suf, pos)
        if found < 0:
            return None
        values.append(label[pos:found])
        pos = found + len(suf)
    return values


def numeric_value(value):
    """Same as RHVoice::dnn::numeric_value: integer or 0."""
    if re.fullmatch(r"-?[0-9]+", value):
        return float(int(value))
    return 0.0


def label_features(model, label):
    """Binary answers to the questions, then numeric field values."""
    out = np.zeros(model.num_label_features(), dtype=np.float32)
    for k, patterns in enumerate(model.questions):
        for p in patterns:
            if glob_match(p, label):
                out[k] = 1.0
                break
    if model.numeric:
        values = split_label(label, model.label_leading, model.field_suffixes)
        if values is not None:
            base = len(model.questions)
            for j, f in enumerate(model.numeric):
                out[base + j] = numeric_value(values[f])
    return out


def load_labelling_format(path):
    """Returns (leading, [(field_name, suffix), ...]) from a language's labelling.xml."""
    doc = ET.parse(path)
    fmt = doc.getroot().find("format") if doc.getroot().tag != "format" else doc.getroot()
    if fmt is None:
        raise ValueError("No <format> in " + path)
    leading = (fmt.text or "").strip()
    fields = []
    for elem in fmt.iterfind("feature"):
        fields.append((elem.get("name"), (elem.tail or "").strip()))
    return leading, fields


def read_label_file(path):
    """HTS label files: the label is the last token on each line."""
    labels = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            toks = line.split()
            if toks:
                labels.append(toks[-1])
    return labels


# ---------------------------------------------------------------- voice.data

def read_voice_data_header(path):
    """Parses the text header of an HTS voice (voice.data) up to [DATA]."""
    header = {}
    with open(path, "rb") as f:
        data = f.read()
    end = data.find(b"[DATA]")
    if end < 0:
        raise ValueError("Not an HTS voice file: " + path)
    for line in data[:end].decode("utf-8", "replace").splitlines():
        if ":" in line and not line.startswith("["):
            k, v = line.split(":", 1)
            header[k.strip()] = v.strip()
    nstates = int(header["NUM_STATES"])
    types = header["STREAM_TYPE"].split(",")
    streams = []
    for t in types:
        streams.append({
            "name": t,
            "vector_length": int(header["VECTOR_LENGTH[%s]" % t]),
            "num_windows": int(header["NUM_WINDOWS[%s]" % t]),
            "is_msd": int(header["IS_MSD[%s]" % t]) != 0,
        })
    return {"num_states": nstates, "streams": streams, "header": header}


_qs_re = re.compile(rb'^QS\s+(\S+)\s*\{(.*)\}\s*$', re.M)
_pat_re = re.compile(r'"((?:[^"\\]|\\.)*)"')


def read_questions_from_text(data):
    """Extracts QS questions (name, [patterns]) from HTS tree or .hed text, in order, without duplicates."""
    seen = set()
    questions = []
    for m in _qs_re.finditer(data):
        name = m.group(1).decode("utf-8", "replace").strip('"')
        if name in seen:
            continue
        seen.add(name)
        body = m.group(2).decode("utf-8", "replace")
        patterns = _pat_re.findall(body)
        if not patterns:
            patterns = [p.strip() for p in body.split(",") if p.strip()]
        questions.append((name, patterns))
    return questions


def read_questions(path):
    with open(path, "rb") as f:
        return read_questions_from_text(f.read())


# ---------------------------------------------------------------- model

class Layer(object):
    def __init__(self, weights, bias, activation=ACT_TANH, weight_type=W_F32):
        self.weights = np.asarray(weights, dtype=np.float32)  # (out, in)
        self.bias = np.asarray(bias, dtype=np.float32)
        self.activation = activation
        self.weight_type = weight_type
        self.qweights = None
        self.row_scales = None
        self.quantize()

    def quantize(self):
        """Makes self.weights equal to what the engine will use."""
        if self.weight_type == W_F16:
            self.weights = self.weights.astype(np.float16).astype(np.float32)
        elif self.weight_type == W_INT8:
            m = np.max(np.abs(self.weights), axis=1)
            scales = np.where(m > 0, m / 127.0, 1.0).astype(np.float32)
            q = np.clip(np.round(self.weights / scales[:, None]), -127, 127).astype(np.int8)
            self.qweights = q
            self.row_scales = scales

    def forward(self, x):
        if self.weight_type == W_INT8:
            y = (self.qweights.astype(np.float32) @ x) * self.row_scales + self.bias
        else:
            y = self.weights @ x + self.bias
        y = y.astype(np.float32)
        if self.activation == ACT_TANH:
            y = np.tanh(y)
        elif self.activation == ACT_RELU:
            y = np.maximum(y, 0)
        elif self.activation == ACT_SIGMOID:
            y = 1.0 / (1.0 + np.exp(-y))
        return y.astype(np.float32)


class Network(object):
    def __init__(self, in_mean, in_scale, layers, out_mean, out_std):
        self.in_mean = np.asarray(in_mean, dtype=np.float32)
        self.in_scale = np.asarray(in_scale, dtype=np.float32)
        self.layers = layers
        self.out_mean = np.asarray(out_mean, dtype=np.float32)
        self.out_std = np.asarray(out_std, dtype=np.float32)
        self.check()

    def check(self):
        n = len(self.in_mean)
        if len(self.in_scale) != n:
            raise ValueError("in_scale size")
        if not self.layers:
            raise ValueError("network without layers")
        for l in self.layers:
            if l.weights.shape[1] != n:
                raise ValueError("layer input size %d != %d" % (l.weights.shape[1], n))
            n = l.weights.shape[0]
            if l.bias.shape != (n,):
                raise ValueError("bias size")
        if len(self.out_mean) != n or len(self.out_std) != n:
            raise ValueError("output normalization size")

    @property
    def input_size(self):
        return len(self.in_mean)

    @property
    def output_size(self):
        return len(self.out_mean)

    def num_parameters(self):
        return sum(l.weights.size + l.bias.size for l in self.layers)

    def forward(self, x):
        y = ((np.asarray(x, dtype=np.float32) - self.in_mean) * self.in_scale).astype(np.float32)
        for l in self.layers:
            y = l.forward(y)
        return (y * self.out_std + self.out_mean).astype(np.float32)


class Model(object):
    def __init__(self, num_states, streams, label_leading, field_suffixes, questions, numeric,
                 dur_net, dur_var, ac_net, variances, version=FILE_VERSION):
        self.version = int(version)
        self.num_states = int(num_states)
        self.streams = streams              # list of dicts: vector_length, num_windows, is_msd
        self.label_leading = label_leading
        self.field_suffixes = list(field_suffixes)
        self.questions = [list(q) for q in questions]  # list of pattern lists
        self.numeric = list(numeric)        # field indices
        self.dur_net = dur_net
        self.dur_var = np.asarray(dur_var, dtype=np.float32)
        self.ac_net = ac_net
        self.variances = np.asarray(variances, dtype=np.float32).reshape(self.num_states, -1)
        self.check()

    def num_label_features(self):
        return len(self.questions) + len(self.numeric)

    def mean_size(self, s):
        return s["vector_length"] * s["num_windows"]

    def mean_offsets(self):
        offs = []
        o = 0
        for s in self.streams:
            offs.append(o)
            o += self.mean_size(s)
        return offs, o

    def msd_offsets(self):
        _, o = self.mean_offsets()
        res = []
        for s in self.streams:
            if s["is_msd"]:
                res.append(o)
                o += 1
            else:
                res.append(-1)
        return res, o

    def predicts_variances(self):
        return self.version >= 2

    def log_variance_offset(self):
        """Offset of the log variances in the acoustic output (version 2)."""
        return self.msd_offsets()[1]

    def acoustic_output_size(self):
        _, row = self.mean_offsets()
        _, total = self.msd_offsets()
        return total + (row if self.predicts_variances() else 0)

    def variances_for(self, ac_output, state):
        """The variances the engine uses, given the acoustic output of a state."""
        floor = self.variances[state].astype(np.float64)
        if not self.predicts_variances():
            return floor
        _, row = self.mean_offsets()
        o = self.log_variance_offset()
        lv = np.minimum(np.asarray(ac_output[o:o + row], dtype=np.float64), MAX_LOG_VARIANCE)
        return np.maximum(np.exp(lv), floor)

    def check(self):
        if self.version not in SUPPORTED_VERSIONS:
            raise ValueError("unsupported version %d" % self.version)
        for f in self.numeric:
            if f >= len(self.field_suffixes):
                raise ValueError("numeric feature refers to a missing field")
        nf = self.num_label_features()
        if self.dur_net.input_size != nf or self.dur_net.output_size != self.num_states:
            raise ValueError("duration network dimensions")
        if len(self.dur_var) != self.num_states:
            raise ValueError("dur_var size")
        if self.ac_net.input_size != nf + self.num_states:
            raise ValueError("acoustic network input size")
        _, row = self.mean_offsets()
        total = self.acoustic_output_size()
        if self.ac_net.output_size != total:
            raise ValueError("acoustic network output size %d != %d" % (self.ac_net.output_size, total))
        if self.variances.shape != (self.num_states, row):
            raise ValueError("variances shape")
        if not np.all(self.variances > 0):
            raise ValueError("variances must be positive")

    def predict_duration(self, feats):
        return self.dur_net.forward(feats)

    def predict_acoustics(self, feats, state):
        x = np.zeros(len(feats) + self.num_states, dtype=np.float32)
        x[:len(feats)] = feats
        x[len(feats) + state] = 1.0
        return self.ac_net.forward(x)


# ---------------------------------------------------------------- binary I/O

class Writer(object):
    def __init__(self, f):
        self.f = f

    def u32(self, v):
        self.f.write(struct.pack("<I", int(v)))

    def u16(self, v):
        self.f.write(struct.pack("<H", int(v)))

    def string(self, s):
        b = s.encode("utf-8")
        if len(b) > 65535:
            raise ValueError("string too long")
        self.u16(len(b))
        self.f.write(b)

    def floats(self, a):
        a = np.ascontiguousarray(np.asarray(a, dtype="<f4").ravel())
        if not np.all(np.isfinite(a)):
            raise ValueError("non-finite value")
        self.f.write(a.tobytes())


class Reader(object):
    def __init__(self, data):
        self.data = data
        self.pos = 0

    def take(self, n):
        if self.pos + n > len(self.data):
            raise ValueError("unexpected end of file")
        b = self.data[self.pos:self.pos + n]
        self.pos += n
        return b

    def u32(self):
        return struct.unpack("<I", self.take(4))[0]

    def u16(self):
        return struct.unpack("<H", self.take(2))[0]

    def string(self):
        return self.take(self.u16()).decode("utf-8")

    def floats(self, n):
        return np.frombuffer(self.take(4 * n), dtype="<f4").astype(np.float32)


def write_network(w, net):
    w.u32(net.input_size)
    w.floats(net.in_mean)
    w.floats(net.in_scale)
    w.u32(len(net.layers))
    for l in net.layers:
        out_n, in_n = l.weights.shape
        w.u32(in_n)
        w.u32(out_n)
        w.u32(l.activation)
        w.u32(l.weight_type)
        if l.weight_type == W_F32:
            w.floats(l.weights)
        elif l.weight_type == W_F16:
            w.f.write(np.ascontiguousarray(l.weights.astype("<f2").ravel()).tobytes())
        else:
            w.floats(l.row_scales)
            w.f.write(np.ascontiguousarray(l.qweights.ravel()).tobytes())
        w.floats(l.bias)
    w.u32(net.output_size)
    w.floats(net.out_mean)
    w.floats(net.out_std)


def read_network(r):
    n_in = r.u32()
    in_mean = r.floats(n_in)
    in_scale = r.floats(n_in)
    layers = []
    for _ in range(r.u32()):
        in_n = r.u32()
        out_n = r.u32()
        act = r.u32()
        wt = r.u32()
        if wt == W_F32:
            weights = r.floats(in_n * out_n).reshape(out_n, in_n)
            l = Layer(weights, np.zeros(out_n), act, W_F32)
        elif wt == W_F16:
            weights = np.frombuffer(r.take(2 * in_n * out_n), dtype="<f2").astype(np.float32).reshape(out_n, in_n)
            l = Layer(weights, np.zeros(out_n), act, W_F16)
        elif wt == W_INT8:
            scales = r.floats(out_n)
            q = np.frombuffer(r.take(in_n * out_n), dtype=np.int8).reshape(out_n, in_n).copy()
            l = Layer(q.astype(np.float32) * scales[:, None], np.zeros(out_n), act, W_F32)
            l.weight_type = W_INT8
            l.qweights = q
            l.row_scales = scales
        else:
            raise ValueError("unknown weight type")
        l.bias = r.floats(out_n)
        layers.append(l)
    n_out = r.u32()
    out_mean = r.floats(n_out)
    out_std = r.floats(n_out)
    return Network(in_mean, in_scale, layers, out_mean, out_std)


def save_model(model, path):
    with open(path, "wb") as f:
        w = Writer(f)
        f.write(FILE_MAGIC)
        w.u32(model.version)
        w.u32(model.num_states)
        w.u32(len(model.streams))
        for s in model.streams:
            w.u32(s["vector_length"])
            w.u32(s["num_windows"])
            w.u32(1 if s["is_msd"] else 0)
        w.string(model.label_leading)
        w.u32(len(model.field_suffixes))
        for suf in model.field_suffixes:
            w.string(suf)
        w.u32(len(model.questions))
        for q in model.questions:
            w.u32(len(q))
            for p in q:
                w.string(p)
        w.u32(len(model.numeric))
        for k in model.numeric:
            w.u32(k)
        write_network(w, model.dur_net)
        w.floats(model.dur_var)
        write_network(w, model.ac_net)
        w.floats(model.variances)
        f.write(END_MAGIC)


def load_model(path):
    with open(path, "rb") as f:
        r = Reader(f.read())
    if r.take(8) != FILE_MAGIC:
        raise ValueError("bad magic")
    version = r.u32()
    if version not in SUPPORTED_VERSIONS:
        raise ValueError("unsupported version %d" % version)
    nstates = r.u32()
    streams = []
    for _ in range(r.u32()):
        streams.append({"vector_length": r.u32(), "num_windows": r.u32(), "is_msd": r.u32() != 0})
    leading = r.string()
    suffixes = [r.string() for _ in range(r.u32())]
    questions = []
    for _ in range(r.u32()):
        questions.append([r.string() for _ in range(r.u32())])
    numeric = [r.u32() for _ in range(r.u32())]
    dur_net = read_network(r)
    dur_var = r.floats(nstates)
    ac_net = read_network(r)
    row = sum(s["vector_length"] * s["num_windows"] for s in streams)
    variances = r.floats(nstates * row)
    if r.take(4) != END_MAGIC:
        raise ValueError("bad end marker")
    if r.pos != len(r.data):
        raise ValueError("trailing data")
    return Model(nstates, streams, leading, suffixes, questions, numeric, dur_net, dur_var, ac_net, variances,
                 version=version)


# ---------------------------------------------------------------- test model

def random_network(rng, n_in, hidden, n_layers, n_out, weight_type, out_mean, out_std):
    layers = []
    prev = n_in
    for i in range(n_layers):
        w = rng.normal(0, 1.0 / np.sqrt(prev), size=(hidden, prev))
        layers.append(Layer(w, rng.normal(0, 0.1, size=hidden), ACT_TANH, weight_type))
        prev = hidden
    w = rng.normal(0, 1.0 / np.sqrt(prev), size=(n_out, prev))
    layers.append(Layer(w, np.zeros(n_out), ACT_LINEAR, weight_type))
    in_mean = np.zeros(n_in)
    in_scale = np.ones(n_in)
    return Network(in_mean, in_scale, layers, out_mean, out_std)


def make_test_model(args):
    voice = read_voice_data_header(args.voice_data)
    questions = read_questions(args.questions or args.voice_data)
    leading, fields = load_labelling_format(args.labelling)
    suffixes = [s for _, s in fields]
    numeric = list(range(len(fields))) if args.numeric else []
    rng = np.random.default_rng(args.seed)
    wt = WEIGHT_TYPES[args.dtype]
    nstates = voice["num_states"]
    streams = voice["streams"]
    nf = len(questions) + len(numeric)
    # Duration: about 3 frames per state.
    dur_net = random_network(rng, nf, args.hidden, args.layers, nstates, wt,
                             np.full(nstates, 3.0), np.full(nstates, 1.0))
    # Acoustics: values in a plausible range, so that the vocoder stays stable.
    out_mean = []
    out_std = []
    for s in streams:
        n = s["vector_length"] * s["num_windows"]
        name = s.get("name", "")
        if s["is_msd"] or name == "LF0":
            m, d = np.full(n, 0.0), np.full(n, 0.01)
            m[0], d[0] = np.log(120.0), 0.1
        elif name == "BAP":
            m, d = np.full(n, -10.0), np.full(n, 1.0)
        else:
            m, d = np.full(n, 0.0), np.full(n, 0.05)
            m[0], d[0] = args.c0, 0.3  # c0 is the log gain
        out_mean.append(m)
        out_std.append(d)
    for s in streams:
        if s["is_msd"]:
            out_mean.append(np.array([2.0]))
            out_std.append(np.array([1.0]))
    row = sum(s["vector_length"] * s["num_windows"] for s in streams)
    if args.version >= 2:
        out_mean.append(np.full(row, np.log(0.01)))
        out_std.append(np.full(row, 0.1))
    out_mean = np.concatenate(out_mean)
    out_std = np.concatenate(out_std)
    ac_net = random_network(rng, nf + nstates, args.hidden, args.layers, len(out_mean), wt, out_mean, out_std)
    variances = np.full((nstates, row), 0.01 if args.version < 2 else 0.001)
    model = Model(nstates, [{k: s[k] for k in ("vector_length", "num_windows", "is_msd")} for s in streams],
                  leading, suffixes, [p for _, p in questions], numeric,
                  dur_net, np.ones(nstates), ac_net, variances, version=args.version)
    save_model(model, args.out)
    print("Written %s: %d questions, %d numeric features, %d + %d parameters" % (
        args.out, len(questions), len(numeric), dur_net.num_parameters(), ac_net.num_parameters()))
    print("WARNING: random weights, the speech will be meaningless. For engine tests only.")


# ---------------------------------------------------------------- commands

def fmt(v):
    return " ".join("%.9g" % x for x in v)


def make_testvectors(args):
    model = load_model(args.model)
    labels = read_label_file(args.labels)
    if args.max:
        labels = labels[:args.max]
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        f.write("RHVDNN-TESTVECTORS 1\n")
        for lab in labels:
            feats = label_features(model, lab)
            f.write("label %s\n" % lab)
            f.write("features %d %s\n" % (len(feats), fmt(feats)))
            d = model.predict_duration(feats)
            f.write("dur %d %s\n" % (len(d), fmt(d)))
            for s in range(model.num_states):
                a = model.predict_acoustics(feats, s)
                f.write("ac %d %d %s\n" % (s, len(a), fmt(a)))
                v = model.variances_for(a, s)
                f.write("var %d %d %s\n" % (s, len(v), fmt(v)))
    print("Written %s: %d labels" % (args.out, len(labels)))


def info(args):
    m = load_model(args.model)
    print("format version: %d (%s variances)" % (m.version, "predicted" if m.predicts_variances() else "fixed"))
    print("states:", m.num_states)
    for i, s in enumerate(m.streams):
        print("stream %d: vector_length=%d windows=%d msd=%d" % (i, s["vector_length"], s["num_windows"], s["is_msd"]))
    print("label format: leading=%r, %d fields" % (m.label_leading, len(m.field_suffixes)))
    print("questions: %d, numeric features: %d" % (len(m.questions), len(m.numeric)))
    for name, net in (("duration", m.dur_net), ("acoustic", m.ac_net)):
        print("%s network: %d -> %d, %d parameters" % (name, net.input_size, net.output_size, net.num_parameters()))
        for i, l in enumerate(net.layers):
            print("  layer %d: %d x %d, act=%d, weights=%d" % (i, l.weights.shape[1], l.weights.shape[0], l.activation, l.weight_type))


def features(args):
    m = load_model(args.model)
    for lab in read_label_file(args.labels):
        f = label_features(m, lab)
        print(lab)
        print("  questions answered yes: %d / %d" % (int(f[:len(m.questions)].sum()), len(m.questions)))
        if m.numeric:
            print("  numeric:", fmt(f[len(m.questions):]))


def extract_questions(args):
    qs = read_questions(args.voice_data)
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        for name, patterns in qs:
            f.write('QS "%s"\t{%s}\n' % (name, ",".join(patterns)))
    print("Written %s: %d questions" % (args.out, len(qs)))


def main():
    parser = argparse.ArgumentParser(description="RHVoice state-level DNN model tool")
    sub = parser.add_subparsers(dest="command")
    sub.required = True

    p = sub.add_parser("make-test-model", help="random-weight model for engine tests")
    p.add_argument("--voice-data", required=True, help="voice.data of the target voice (dimensions and questions)")
    p.add_argument("--labelling", required=True, help="labelling.xml of the voice language")
    p.add_argument("--questions", help="questions .hed file (default: questions from voice.data)")
    p.add_argument("--out", required=True)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--dtype", choices=sorted(WEIGHT_TYPES), default="int8")
    p.add_argument("--no-numeric", dest="numeric", action="store_false", help="do not use numeric label fields")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--c0", type=float, default=7.0, help="mean of the first spectral coefficient (loudness)")
    p.add_argument("--version", type=int, choices=SUPPORTED_VERSIONS, default=FILE_VERSION, help="file format version")
    p.set_defaults(func=make_test_model)

    p = sub.add_parser("make-testvectors", help="reference outputs for RHVoice-dnn-tool check")
    p.add_argument("--model", required=True)
    p.add_argument("--labels", required=True, help="HTS label file (label = last token of each line)")
    p.add_argument("--out", required=True)
    p.add_argument("--max", type=int, default=0)
    p.set_defaults(func=make_testvectors)

    p = sub.add_parser("info")
    p.add_argument("model")
    p.set_defaults(func=info)

    p = sub.add_parser("features", help="show label features")
    p.add_argument("model")
    p.add_argument("labels")
    p.set_defaults(func=features)

    p = sub.add_parser("extract-questions", help="write the questions of a voice.data as a .hed file")
    p.add_argument("--voice-data", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=extract_questions)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
