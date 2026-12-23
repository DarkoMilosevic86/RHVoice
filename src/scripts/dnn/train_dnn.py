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

"""Training of RHVoice state-level DNN models (dnn.data).

Inputs (all produced by the usual RHVoice/HTS voice building process):
  * state-level alignments (HSMMAlign -f), one .lab file per utterance:
    "start end full_context_label[state] ..." with times in 100 ns units;
  * HTK feature files (data/cmp/*.cmp): mgc, lf0, bap with their delta
    windows, exactly as the decision trees were trained on;
  * the HTS voice (.htsvoice / voice.data): stream dimensions;
  * the question set (.hed) and the language's labelling.xml.

Steps: "prepare" (features and targets -> .npz), "train" (PyTorch, CPU or
GPU) and export to dnn.data, followed by an evaluation and test vectors for
RHVoice-dnn-tool check. See doc/dnn-hmm/README.md.

Requires: numpy, torch.
"""

import argparse
import json
import math
import multiprocessing
import os
import re
import struct
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rhvoice_dnn as rd  # noqa: E402

LF0_UNVOICED = -1.0e+10


# ---------------------------------------------------------------- input data

def read_htk(path):
    """Reads an HTK parameter file written by addhtkheader.pl (native byte order)."""
    with open(path, "rb") as f:
        data = f.read()
    for order in ("<", ">"):
        n, period, size, kind = struct.unpack(order + "iihh", data[:12])
        if n > 0 and size > 0 and size % 4 == 0 and 12 + n * size == len(data):
            arr = np.frombuffer(data[12:], dtype=order + "f4").reshape(n, size // 4)
            return arr.astype(np.float32), period
    raise ValueError("Not an HTK parameter file: " + path)


_state_re = re.compile(r"^(.*)\[(\d+)\]$")


def read_state_alignment(path, frame_period_100ns, num_states):
    """Returns a list of (label, [start_frame, ...], [end_frame, ...]) per phone."""
    phones = []
    cur = None
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            toks = line.split()
            if len(toks) < 3:
                continue
            m = _state_re.match(toks[2])
            if not m:
                raise ValueError("%s: not a state-level alignment (HSMMAlign -f): %s" % (path, line.strip()))
            label = m.group(1)
            state = int(m.group(2)) - 2
            start = int(round(int(toks[0]) / frame_period_100ns))
            end = int(round(int(toks[1]) / frame_period_100ns))
            if state == 0:
                if cur is not None:
                    phones.append(cur)
                cur = (label, [], [])
            if cur is None or cur[0] != label or len(cur[1]) != state:
                raise ValueError("%s: unexpected state sequence near: %s" % (path, line.strip()))
            cur[1].append(start)
            cur[2].append(end)
    if cur is not None:
        phones.append(cur)
    for p in phones:
        if len(p[1]) != num_states:
            raise ValueError("%s: phone %s has %d states" % (path, p[0], len(p[1])))
    return phones


class FastFeatures(object):
    """Same features as rhvoice_dnn.label_features, using compiled regexes."""

    def __init__(self, questions, leading, suffixes, numeric):
        self.res = []
        for patterns in questions:
            alts = []
            for p in patterns:
                alts.append("".join(".*" if c == "*" else ("." if c == "?" else re.escape(c)) for c in p))
            self.res.append(re.compile("(?:%s)\\Z" % "|".join(alts), re.S))
        self.leading = leading
        self.suffixes = suffixes
        self.numeric = numeric

    def __call__(self, label):
        q = np.fromiter((1 if r.match(label) else 0 for r in self.res), dtype=np.uint8, count=len(self.res))
        n = np.zeros(len(self.numeric), dtype=np.float32)
        if self.numeric:
            values = rd.split_label(label, self.leading, self.suffixes)
            if values is not None:
                for j, f in enumerate(self.numeric):
                    n[j] = rd.numeric_value(values[f])
        return q, n


_worker_features = None


def _init_worker(args):
    global _worker_features
    _worker_features = FastFeatures(*args)


def _compute(label):
    return _worker_features(label)


def select_numeric_fields(labels, leading, fields, min_distinct=3):
    """Fields whose values are integers (or 'x') with at least min_distinct distinct values."""
    values = [set() for _ in fields]
    ok = [True] * len(fields)
    failed = 0
    for lab in labels:
        v = rd.split_label(lab, leading, [s for _, s in fields])
        if v is None:
            failed += 1
            continue
        for i, x in enumerate(v):
            if not ok[i]:
                continue
            if x == "x" or x == "xx":
                continue
            if re.fullmatch(r"-?[0-9]+", x):
                values[i].add(int(x))
            else:
                ok[i] = False
    if failed > 0.01 * max(1, len(labels)):
        print("WARNING: %d of %d labels do not follow labelling.xml; numeric features may be wrong" % (failed, len(labels)))
    sel = [i for i in range(len(fields)) if ok[i] and len(values[i]) >= min_distinct]
    return sel


def stream_layout(voice):
    """Column ranges of every stream in the cmp vectors (window-major per stream)."""
    layout = []
    o = 0
    for s in voice["streams"]:
        n = s["vector_length"] * s["num_windows"]
        layout.append((o, o + n))
        o += n
    return layout, o


def prepare(args):
    voice = rd.read_voice_data_header(args.voice)
    nstates = voice["num_states"]
    header = voice["header"]
    sr = int(header["SAMPLING_FREQUENCY"])
    fp = int(header["FRAME_PERIOD"])
    frame_period_100ns = fp * 1e7 / sr
    layout, cmp_dim = stream_layout(voice)
    msd_streams = [i for i, s in enumerate(voice["streams"]) if s["is_msd"]]

    questions = rd.read_questions(args.questions)
    if not questions:
        raise SystemExit("No questions in " + args.questions)
    leading, fields = rd.load_labelling_format(args.labelling)
    suffixes = [s for _, s in fields]

    names = sorted(f[:-4] for f in os.listdir(args.align_dir) if f.endswith(".lab"))
    utts = []
    all_labels = []
    for name in names:
        cmp_path = os.path.join(args.cmp_dir, name + ".cmp")
        if not os.path.isfile(cmp_path):
            print("Skipping %s: no cmp file" % name)
            continue
        phones = read_state_alignment(os.path.join(args.align_dir, name + ".lab"), frame_period_100ns, nstates)
        utts.append((name, cmp_path, phones))
        all_labels.extend(p[0] for p in phones)
    if not utts:
        raise SystemExit("No utterances found")
    print("Utterances: %d, phones: %d" % (len(utts), len(all_labels)))

    numeric = select_numeric_fields(all_labels, leading, fields) if args.numeric else []
    print("Questions: %d, numeric fields: %d (%s)" % (len(questions), len(numeric),
                                                     ", ".join(fields[i][0] for i in numeric)))

    # Label features (parallel, cached per distinct label).
    distinct = sorted(set(all_labels))
    print("Computing features for %d distinct labels..." % len(distinct))
    t0 = time.time()
    init = ([p for _, p in questions], leading, suffixes, numeric)
    with multiprocessing.Pool(args.jobs or None, initializer=_init_worker, initargs=(init,)) as pool:
        feats = pool.map(_compute, distinct, chunksize=256)
    index = {lab: i for i, lab in enumerate(distinct)}
    fq = np.stack([f[0] for f in feats])
    fn = np.stack([f[1] for f in feats]) if numeric else np.zeros((len(distinct), 0), np.float32)
    print("  done in %.0f s" % (time.time() - t0))

    # Self-check: the fast features must equal the reference implementation.
    ref_model = rd.Model.__new__(rd.Model)
    ref_model.questions = [p for _, p in questions]
    ref_model.numeric = numeric
    ref_model.label_leading = leading
    ref_model.field_suffixes = suffixes
    rng = np.random.default_rng(0)
    for k in rng.choice(len(distinct), size=min(50, len(distinct)), replace=False):
        ref = rd.label_features(ref_model, distinct[k])
        got = np.concatenate([fq[k].astype(np.float32), fn[k]])
        if not np.array_equal(ref, got):
            raise SystemExit("Internal error: feature mismatch for " + distinct[k])

    # Targets per phone and state.
    P = len(all_labels)
    phone_feat = np.zeros(P, dtype=np.int32)
    phone_utt = np.zeros(P, dtype=np.int32)
    dur = np.zeros((P, nstates), dtype=np.float32)
    mean = np.zeros((P, nstates, cmp_dim), dtype=np.float32)
    valid = np.zeros((P, nstates, cmp_dim), dtype=np.bool_)
    voiced = np.zeros((P, nstates, len(msd_streams)), dtype=np.float32)
    # within-state variance of the frames of every instance, and their number
    wvar = np.zeros((P, nstates, cmp_dim), dtype=np.float32)
    nfr = np.zeros((P, nstates, cmp_dim), dtype=np.uint16)
    # pooled within-state variance accumulators
    sq = np.zeros((nstates, cmp_dim), dtype=np.float64)
    cnt = np.zeros((nstates, cmp_dim), dtype=np.float64)
    p = 0
    mismatched = 0
    for u, (name, cmp_path, phones) in enumerate(utts):
        cmp, period = read_htk(cmp_path)
        if cmp.shape[1] != cmp_dim:
            raise SystemExit("%s: %d values per frame, the voice needs %d" % (cmp_path, cmp.shape[1], cmp_dim))
        T = cmp.shape[0]
        if phones and abs(phones[-1][2][-1] - T) > 3:
            mismatched += 1
        for label, starts, ends in phones:
            phone_feat[p] = index[label]
            phone_utt[p] = u
            for s in range(nstates):
                a = min(starts[s], T)
                b = min(ends[s], T)
                dur[p, s] = ends[s] - starts[s]
                if b <= a:
                    continue
                x = cmp[a:b]
                ok = x > (LF0_UNVOICED / 2)
                for k, si in enumerate(msd_streams):
                    lo, hi = layout[si]
                    voiced[p, s, k] = ok[:, lo].mean()
                n = ok.sum(axis=0)
                has = n > 0
                m = np.where(ok, x, 0).sum(axis=0) / np.maximum(n, 1)
                mean[p, s] = m
                valid[p, s] = has
                d = np.where(ok, x - m, 0)
                ss = (d * d).sum(axis=0)
                sq[s] += ss
                cnt[s] += n
                wvar[p, s] = ss / np.maximum(n, 1)
                nfr[p, s] = np.minimum(n, 65535)
            p += 1
    if mismatched:
        print("WARNING: %d utterances have alignments that do not match the cmp length" % mismatched)
    # In msd streams, the state mean only counts when the state is mostly voiced.
    for k, si in enumerate(msd_streams):
        lo, hi = layout[si]
        valid[:, :, lo:hi] &= (voiced[:, :, k:k + 1] >= 0.5)
    variances = (sq / np.maximum(cnt, 1)).astype(np.float32)

    np.savez_compressed(args.out,
                        fq=fq, fn=fn, phone_feat=phone_feat, phone_utt=phone_utt,
                        dur=dur, mean=mean, valid=valid, voiced=voiced, variances=variances,
                        wvar=wvar, nfr=nfr,
                        utt_names=np.array([u[0] for u in utts]),
                        distinct=np.array(distinct),
                        meta=json.dumps({
                            "num_states": nstates,
                            "streams": [{k: s[k] for k in ("name", "vector_length", "num_windows", "is_msd")} for s in voice["streams"]],
                            "msd_streams": msd_streams,
                            "questions": [p for _, p in questions],
                            "question_names": [n for n, _ in questions],
                            "leading": leading,
                            "suffixes": suffixes,
                            "field_names": [n for n, _ in fields],
                            "numeric": numeric,
                            "frame_ms": 1000.0 * fp / sr,
                        }))
    print("Written " + args.out)


# ---------------------------------------------------------------- training

def load_prepared(path):
    d = np.load(path, allow_pickle=False)
    data = {k: d[k] for k in d.files}
    data["meta"] = json.loads(str(data["meta"]))
    return data


def split_utterances(n_utts, valid_every):
    utt = np.arange(n_utts)
    return utt[utt % valid_every != 0], utt[utt % valid_every == 0]


# Increase when the same data would give a different model: export-voice then trains again.
TRAINER_VERSION = 5

PAUSE_NAMES = ("pau", "sil")


def read_vowels(path):
    """Names of the vowels in phonemes.xml (vc="+")."""
    import xml.etree.ElementTree as xml
    return {e.get("name") for e in xml.parse(path).iterfind("phoneme") if e.get("vc") == "+"}


def keep_vowels_voiced(data, vowels, layout):
    """Speakers often whisper the ends of sentences, and the network learns to do the same.
    Teach it that vowels are voiced: the voicing target of their unvoiced states is changed,
    and their aperiodicity (noise) is not learned. Their lf0 is not known and was never
    learned; the network generalizes it from the voiced states. Changes data in place."""
    meta = data["meta"]
    if "name" not in meta["field_names"]:
        print("WARNING: no phoneme name in the labels, the voicing of vowels is left as recorded")
        return
    c = meta["field_names"].index("name")
    is_vowel = []
    for lab in data["distinct"]:
        v = rd.split_label(str(lab), meta["leading"], meta["suffixes"])
        is_vowel.append(v is not None and v[c] in vowels)
    is_vowel = np.array(is_vowel, dtype=bool)[data["phone_feat"]]
    for k in range(len(meta["msd_streams"])):
        whispered = is_vowel[:, None] & (data["voiced"][:, :, k] < 0.5)
        data["voiced"][:, :, k][whispered] = 1.0
        for s, (lo, hi) in zip(meta["streams"], layout):
            if s["name"].upper() == "BAP":
                data["valid"][:, :, lo:hi] &= ~whispered[:, :, None]
        print("Vowels: %d phones; %.1f %% of their states were unvoiced and are learned as voiced"
              % (is_vowel.sum(), 100.0 * whispered.sum() / max(1, is_vowel.sum() * whispered.shape[1])))


def phrase_final_phones(data):
    """True for the phones of the last syllable of a phrase."""
    meta = data["meta"]
    if "syl_pos_in_phrase_bw" not in meta["field_names"]:
        return np.zeros(len(data["phone_feat"]), dtype=bool)
    c = meta["field_names"].index("syl_pos_in_phrase_bw")
    final = []
    for lab in data["distinct"]:
        v = rd.split_label(str(lab), meta["leading"], meta["suffixes"])
        final.append(v is not None and v[c] == "1")
    return np.array(final, dtype=bool)[data["phone_feat"]]


def continuous_lf0(data, lo, n_static, is_speech, final, fill_weight, final_weight):
    """Targets of the log f0 for training: a continuous contour within every phrase.

    The states without f0 get values interpolated in time between the voiced states around
    them, never across a pause; their deltas are not learned. Returns (mean, weight) for the
    static values: the weight is 1 for recorded f0, fill_weight for interpolated f0 and 0
    where nothing is learned, multiplied by final_weight in the last syllable of a phrase."""
    dur = data["dur"].astype(np.float64)
    P, S = dur.shape
    valid = data["valid"][:, :, lo:lo + n_static]
    mean = data["mean"][:, :, lo:lo + n_static].copy()
    weight = valid.astype(np.float32)
    ends = np.cumsum(dur.reshape(-1))
    centres = (ends - dur.reshape(-1) / 2).reshape(P, S)
    # a phrase ends at a pause or at the end of the utterance
    utt = data["phone_utt"]
    cut = np.ones(P, dtype=bool)
    cut[1:] = (utt[1:] != utt[:-1]) | (is_speech[1:] != is_speech[:-1])
    starts = np.nonzero(cut)[0]
    for a, b in zip(starts, np.append(starts[1:], P)):
        if not is_speech[a]:
            continue
        t = centres[a:b].reshape(-1)
        for j in range(n_static):
            ok = valid[a:b, :, j].reshape(-1)
            if not ok.any() or ok.all():
                continue
            m = mean[a:b, :, j].reshape(-1)
            m = np.where(ok, m, np.interp(t, t[ok], m[ok]))
            mean[a:b, :, j] = m.reshape(b - a, S)
            weight[a:b, :, j] = np.where(ok, 1.0, fill_weight).reshape(b - a, S)
    weight[final] *= final_weight
    return mean, weight


def context_keys(data):
    """(phoneme, distance from the end of the phrase, stress) of every distinct label."""
    meta = data["meta"]
    names = meta["field_names"]
    cols = [names.index(n) if n in names else -1 for n in ("name", "syl_pos_in_phrase_bw", "syl_stress")]
    keys = []
    for lab in data["distinct"]:
        v = rd.split_label(str(lab), meta["leading"], meta["suffixes"])
        if v is None or cols[0] < 0:
            keys.append(("", "", ""))
            continue
        name, pos, stress = [v[c] if c >= 0 else "" for c in cols]
        keys.append((name, pos if pos in ("1", "2") else "", stress))
    return keys


def group_means(groups, phone_feat, values, use):
    """Mean of the values of the phones in use, by the group of their label; returns the
    mean and the number of phones in the group, for every phone."""
    ids = {g: i for i, g in enumerate(sorted(set(groups)))}
    g = np.array([ids[x] for x in groups])[phone_feat]
    n = np.bincount(g[use], minlength=len(ids))
    t = np.bincount(g[use], weights=values[use], minlength=len(ids))
    return (t / np.maximum(n, 1))[g], n[g]


def lf0_levels(data, lo, tr_p, min_count=20, prior=10.0):
    """How much higher or lower than usual every utterance was read, in log f0.

    A phone is compared with the average of the same phoneme in the same position, so that
    the contents of the utterance do not matter; short utterances are pulled towards 0."""
    phone_feat, phone_utt = data["phone_feat"], data["phone_utt"]
    ok = data["valid"][:, :, lo]
    n = ok.sum(1)
    value = np.where(ok, data["mean"][:, :, lo], 0).sum(1, dtype=np.float64) / np.maximum(n, 1)
    use = tr_p[n[tr_p] > 0]
    keys = context_keys(data)
    expected = np.full(len(value), value[use].mean() if len(use) else 0.0)
    for groups in ([k[0] for k in keys], keys):
        m, count = group_means(groups, phone_feat, value, use)
        expected = np.where(count >= min_count, m, expected)
    voiced = n > 0
    n_utts = len(data["utt_names"])
    u = phone_utt[voiced]
    # errors of the f0 extraction must not shift the whole utterance
    e = np.clip(value - expected, -0.4, 0.4)[voiced]
    level = np.bincount(u, weights=e, minlength=n_utts) / (np.bincount(u, minlength=n_utts) + prior)
    return level - level[phone_utt[use]].mean() if len(use) else level


def analyse_tempo(data, tr_p, min_count=20, prior=15.0):
    """Speaking rate of every utterance, pauses excluded.

    The expected duration of a phone is the average one of the same phoneme in the
    same position (distance from the end of the phrase, stress). The rate of an
    utterance compares its phones with the expected ones; short utterances are pulled
    towards 1, because a few phones say little about the rate.
    Returns (is_speech, expected, rate), one value per phone; durations are in frames."""
    keys = context_keys(data)
    speech_label = np.array([k[0] not in PAUSE_NAMES for k in keys])
    phone_feat, phone_utt = data["phone_feat"], data["phone_utt"]
    is_speech = speech_label[phone_feat]
    total = data["dur"].sum(1).astype(np.float64)
    train_speech = tr_p[is_speech[tr_p]]
    if not len(train_speech):
        raise SystemExit("No speech phones in the training data")

    expected = np.full(len(total), total[train_speech].mean())
    for groups in ([k[0] for k in keys], keys):
        m, n = group_means(groups, phone_feat, total, train_speech)
        expected = np.where(n >= min_count, m, expected)
    n_utts = len(data["utt_names"])
    u = phone_utt[is_speech]
    base = prior * total[train_speech].mean()
    rate = ((np.bincount(u, weights=total[is_speech], minlength=n_utts) + base)
            / (np.bincount(u, weights=expected[is_speech], minlength=n_utts) + base))
    # keep the average rate of the voice
    rate /= np.exp(np.log(rate[phone_utt[train_speech]]).mean())
    return is_speech, expected, np.clip(rate, 0.5, 2.0)[phone_utt]


def tempo_spread(total, expected, utt, min_phones=20):
    """Standard deviation, in percent, of the speaking rate between utterances."""
    n = np.bincount(utt)
    ok = n >= min_phones
    if ok.sum() < 2:
        return None
    r = np.bincount(utt, weights=total)[ok] / np.bincount(utt, weights=expected)[ok]
    return float(np.std(np.log(np.maximum(r, 1e-3))) * 100)


def loudness_change(before, after, points=64):
    """Change of the loudness (natural log of the amplitude) between two sets of mel-cepstra,
    one per row. The frequency axis is the warped one, which is close enough."""
    w = (np.arange(points) + 0.5) * np.pi / points
    basis = np.cos(np.outer(np.arange(before.shape[1]), w))
    power = [np.exp(2 * np.minimum(c.astype(np.float64) @ basis, 20)).mean() for c in (before, after)]
    return float(0.5 * np.log(power[1] / power[0]))


def build_torch_net(torch, n_in, hidden, layers, n_out, dropout):
    mods = []
    prev = n_in
    for _ in range(layers):
        mods.append(torch.nn.Linear(prev, hidden))
        mods.append(torch.nn.Tanh())
        if dropout > 0:
            mods.append(torch.nn.Dropout(dropout))
        prev = hidden
    mods.append(torch.nn.Linear(prev, n_out))
    return torch.nn.Sequential(*mods)


def to_rd_network(torch_net, in_mean, in_scale, out_mean, out_std, weight_type):
    layers = []
    linears = [m for m in torch_net if m.__class__.__name__ == "Linear"]
    for i, lin in enumerate(linears):
        act = rd.ACT_LINEAR if i + 1 == len(linears) else rd.ACT_TANH
        w = lin.weight.detach().cpu().numpy().astype(np.float32)
        b = lin.bias.detach().cpu().numpy().astype(np.float32)
        layers.append(rd.Layer(w, b, act, weight_type))
    return rd.Network(in_mean, in_scale, layers, out_mean, out_std)


def fit(torch, net, make_batch, n_train, n_valid, loss_fn, args, what):
    opt = torch.optim.Adam(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)
    best = (float("inf"), None)
    bad = 0
    rng = np.random.default_rng(args.seed)
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        net.train()
        perm = rng.permutation(n_train)
        total = 0.0
        for i in range(0, n_train, args.batch):
            x, y = make_batch(perm[i:i + args.batch], True)
            opt.zero_grad()
            loss = loss_fn(net(x), y)
            loss.backward()
            opt.step()
            total += loss.item() * len(perm[i:i + args.batch])
        net.eval()
        vtotal = 0.0
        with torch.no_grad():
            for i in range(0, n_valid, 4096):
                idx = np.arange(i, min(n_valid, i + 4096))
                x, y = make_batch(idx, False)
                vtotal += float(loss_fn(net(x), y)) * len(idx)
        vloss = vtotal / max(1, n_valid)
        sched.step(vloss)
        print("%s epoch %3d: train %.4f  valid %.4f  (%.0f s)" % (what, epoch, total / n_train, vloss, time.time() - t0))
        if vloss < best[0] - 1e-4:
            best = (vloss, {k: v.clone() for k, v in net.state_dict().items()})
            bad = 0
        else:
            bad += 1
            if bad >= args.patience:
                print("%s: early stopping" % what)
                break
    net.load_state_dict(best[1])
    return best[0]


def evaluate(model, data, idx, layout, msd_streams, frame_ms, mgc_stream=0):
    """Objective errors on held-out phones, with the exported (quantized) model."""
    meta = data["meta"]
    S = model.num_states
    fq, fn = data["fq"], data["fn"]
    pf = data["phone_feat"][idx]
    feats = np.concatenate([fq[pf].astype(np.float32), fn[pf]], axis=1)
    dur_pred = np.stack([model.predict_duration(f) for f in feats])
    dur_true = data["dur"][idx]
    res = {}
    res["dur_rmse_ms_per_phone"] = float(np.sqrt(np.mean((dur_pred.sum(1) - dur_true.sum(1)) ** 2)) * frame_ms)
    if "is_speech" in data:
        # without pauses; the recorded durations are compared as they are, with their tempo
        sp = data["is_speech"][idx]
        pt, tt = dur_pred.sum(1)[sp], dur_true.sum(1)[sp]
        res["dur_rmse_ms_per_speech_phone"] = float(np.sqrt(np.mean((pt - tt) ** 2)) * frame_ms)
        if (~sp).any():
            res["pause_mean_ms"] = float(dur_pred.sum(1)[~sp].mean() * frame_ms)
            res["pause_mean_ms_recorded"] = float(dur_true.sum(1)[~sp].mean() * frame_ms)
        ex, ut = data["expected_dur"][idx][sp], data["phone_utt"][idx][sp]
        res["tempo_spread_percent"] = tempo_spread(pt, ex, ut)
        res["tempo_spread_percent_recorded"] = tempo_spread(tt, ex, ut)
    ac = np.stack([np.stack([model.predict_acoustics(f, s) for s in range(S)]) for f in feats])
    mean, valid, voiced = data["mean"][idx], data["valid"][idx], data["voiced"][idx]
    _, msd_total = model.msd_offsets()
    for si, (lo, hi) in enumerate(layout):
        name = meta["streams"][si]["name"]
        n_static = meta["streams"][si]["vector_length"]
        e = (ac[:, :, lo:lo + n_static] - mean[:, :, lo:lo + n_static])
        v = valid[:, :, lo:lo + n_static]
        if si == mgc_stream and n_static > 1:
            ee = (e[:, :, 1:] ** 2) * v[:, :, 1:]
            per = ee.sum(-1)
            ok = v[:, :, 1:].all(-1)
            res["mgc_state_mcd_db"] = float((10.0 / math.log(10)) * np.mean(np.sqrt(2 * per[ok])))
        elif meta["streams"][si]["is_msd"]:
            ok = v[:, :, 0]
            cents = e[:, :, 0] * 1200 / math.log(2)
            res["lf0_rmse_cents"] = float(np.sqrt(np.mean(cents[ok] ** 2)))
            # The median is not affected by errors of the f0 extraction (octave jumps).
            res["lf0_median_abs_cents"] = float(np.median(np.abs(cents[ok])))
            if "lf0_level" in data:
                # the error that remains when the pitch of the utterance is not counted
                lv = cents + (data["lf0_level"][data["phone_utt"][idx]] * 1200 / math.log(2))[:, None]
                res["lf0_rmse_cents_even"] = float(np.sqrt(np.mean(lv[ok] ** 2)))
            if "phrase_final" in data:
                fin = ok & data["phrase_final"][idx][:, None]
                if fin.any():
                    res["lf0_rmse_cents_phrase_end"] = float(np.sqrt(np.mean(cents[fin] ** 2)))
                    # above 0: the voice is higher than the recordings
                    res["lf0_bias_cents_phrase_end"] = float(np.mean(cents[fin]))
        else:
            res["%s_rmse" % name.lower()] = float(np.sqrt(np.mean(e[v] ** 2)))
    offs, _ = model.msd_offsets()
    for k, si in enumerate(msd_streams):
        p = 1 / (1 + np.exp(-ac[:, :, offs[si]]))
        res["vuv_error_percent"] = float(np.mean((p >= 0.5) != (voiced[:, :, k] >= 0.5)) * 100)
    if "wvar" in data:
        # How well the variances fit the frames: Gaussian negative log likelihood per
        # frame and dimension (lower is better), for the variances the engine will use.
        var = np.stack([np.stack([model.variances_for(ac[i, s], s) for s in range(S)]) for i in range(len(idx))])
        _, row = model.mean_offsets()
        err = data["wvar"][idx].astype(np.float64) + (ac[:, :, :row] - mean) ** 2
        w = data["nfr"][idx].astype(np.float64) * valid
        nll = 0.5 * (np.log(2 * np.pi * var) + err / var)
        for si, (lo, hi) in enumerate(layout):
            name = meta["streams"][si]["name"].lower()
            ww = w[:, :, lo:hi]
            res["%s_frame_nll" % name] = float((nll[:, :, lo:hi] * ww).sum() / max(ww.sum(), 1))
    return res


def train(args):
    import torch
    torch.manual_seed(args.seed)
    if args.threads:
        torch.set_num_threads(args.threads)
    dev = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) or args.device == "cuda" else "cpu")
    print("Training on", dev)

    data = load_prepared(args.data)
    meta = data["meta"]
    S = meta["num_states"]
    streams = meta["streams"]
    msd_streams = meta["msd_streams"]
    layout = []
    o = 0
    for s in streams:
        n = s["vector_length"] * s["num_windows"]
        layout.append((o, o + n))
        o += n
    D = o
    nmsd = len(msd_streams)
    if args.vowels == "voiced":
        if args.phonemes:
            keep_vowels_voiced(data, read_vowels(args.phonemes), layout)
        else:
            print("WARNING: --phonemes is not set, the voicing of vowels is left as recorded")
    predict_var = args.variances == "predicted"
    if predict_var and "wvar" not in data:
        print("WARNING: %s was made by an older version of prepare (no per-state variances);"
              " run the prepare stage again. Using fixed variances." % args.data)
        predict_var = False
    print("Variances: " + ("predicted by the network (format version 2)" if predict_var else "fixed table (format version 1)"))
    fq, fn = data["fq"], data["fn"]
    phone_feat, phone_utt = data["phone_feat"], data["phone_utt"]
    n_utts = len(data["utt_names"])
    tr_u, va_u = split_utterances(n_utts, args.valid_every)
    is_valid = np.isin(phone_utt, va_u)
    tr_p = np.nonzero(~is_valid)[0]
    va_p = np.nonzero(is_valid)[0]
    print("Phones: train %d, valid %d" % (len(tr_p), len(va_p)))

    NQ, NN = fq.shape[1], fn.shape[1]
    NF = NQ + NN
    # input normalization (train phones), in chunks to limit memory
    acc = np.zeros(NF)
    acc2 = np.zeros(NF)
    for i in range(0, len(tr_p), 8192):
        fi = phone_feat[tr_p[i:i + 8192]]
        X = np.concatenate([fq[fi].astype(np.float64), fn[fi].astype(np.float64)], axis=1)
        acc += X.sum(0)
        acc2 += (X * X).sum(0)
    in_mean = (acc / len(tr_p)).astype(np.float32)
    in_std = np.sqrt(np.maximum(acc2 / len(tr_p) - (acc / len(tr_p)) ** 2, 0))
    in_scale = np.where(in_std > 1e-6, 1.0 / np.maximum(in_std, 1e-6), 0.0).astype(np.float32)
    fq_t = torch.from_numpy(fq).to(dev)
    fn_t = torch.from_numpy(fn).to(dev)
    in_mean_t = torch.from_numpy(in_mean).to(dev)
    in_scale_t = torch.from_numpy(in_scale).to(dev)
    pf_t = torch.from_numpy(phone_feat.astype(np.int64)).to(dev)

    def inputs(phones):
        fi = pf_t[phones]
        x = torch.cat([fq_t[fi].float(), fn_t[fi]], dim=1)
        return (x - in_mean_t) * in_scale_t

    # ---- duration
    dur = data["dur"]
    is_speech, expected, rate = analyse_tempo(data, tr_p)
    data["is_speech"], data["expected_dur"] = is_speech, expected
    even = args.tempo == "even"
    print("Tempo: %s; speaking rate of the utterances: spread %.1f %%, range %.2f .. %.2f; pauses: %.1f %% of phones"
          % (args.tempo, np.std(np.log(rate[is_speech])) * 100, rate.min(), rate.max(), 100 * np.mean(~is_speech)))
    dur_w = np.ones_like(dur)
    if even:
        # Learn the average rate of the speaker: remove the rate of every utterance.
        dur = np.where(is_speech[:, None], dur / rate[:, None], dur).astype(np.float32)
        # Long pauses must not dominate the error: normalize by the spread of the
        # speech phones, and reduce the weight of the pauses. The full correction (without
        # the square root) leaves them so little weight that they come out much too short.
        tr_s, tr_pau = tr_p[is_speech[tr_p]], tr_p[~is_speech[tr_p]]
        d_mean = dur[tr_s].mean(0)
        d_std = np.maximum(dur[tr_s].std(0), 1e-3)
        if len(tr_pau):
            pau_ms = np.maximum(((dur[tr_pau] - d_mean) ** 2).mean(0), 1e-6)
            dur_w[~is_speech] = np.minimum(d_std / np.sqrt(pau_ms), 1.0)
    else:
        d_mean = dur[tr_p].mean(0)
        d_std = np.maximum(dur[tr_p].std(0), 1e-3)
    dur_w = torch.from_numpy(dur_w).to(dev)
    dur_n = torch.from_numpy(((dur - d_mean) / d_std).astype(np.float32)).to(dev)
    tr_pt = torch.from_numpy(tr_p).to(dev)
    va_pt = torch.from_numpy(va_p).to(dev)

    def dur_batch(idx, training):
        ph = (tr_pt if training else va_pt)[torch.from_numpy(np.asarray(idx)).to(dev)]
        return inputs(ph), (dur_n[ph], dur_w[ph])

    dur_net = build_torch_net(torch, NF, args.dur_hidden, args.dur_layers, S, args.dropout).to(dev)

    # the length of the whole phone is what is heard, not how it is divided into states
    d_std_t = torch.from_numpy(np.asarray(d_std, np.float32)).to(dev)
    tot_std = float(np.sqrt((np.asarray(d_std, np.float64) ** 2).sum()))

    def dur_loss(out, target):
        e = out - target[0]
        l = (target[1] * e ** 2).mean()
        if args.dur_phone_weight:
            t = (e * d_std_t).sum(1) / tot_std
            l = l + args.dur_phone_weight * (target[1].mean(1) * t ** 2).mean()
        return l

    fit(torch, dur_net, dur_batch, len(tr_p), len(va_p), dur_loss, args, "duration")

    # ---- acoustics
    mean, valid, voiced = data["mean"], data["valid"], data["voiced"]
    if args.lf0_level == "even":
        # Learn the average pitch of the speaker: the network cannot know from the text that
        # an utterance was read higher or lower than the others, and would average them.
        mean = mean.copy()
        for si in msd_streams:
            lo = layout[si][0]
            level = lf0_levels(data, lo, tr_p)
            print("Pitch of the utterances: spread %.0f cents, range %.0f .. %.0f; made even"
                  % tuple(1200 / math.log(2) * x for x in (level.std(), level.min(), level.max())))
            mean[:, :, lo] -= np.where(valid[:, :, lo], level[phone_utt][:, None], 0).astype(np.float32)
            data["lf0_level"] = level
    tr_mean = mean[tr_p]
    tr_valid = valid[tr_p]
    o_mean = np.zeros(D, np.float32)
    o_std = np.ones(D, np.float32)
    glob_var = np.ones(D)
    for j in range(D):
        v = tr_mean[:, :, j][tr_valid[:, :, j]]
        if v.size:
            o_mean[j] = v.mean()
            o_std[j] = max(v.std(), 1e-4)
            glob_var[j] = v.var()
    del tr_mean
    mean_n = torch.from_numpy(((mean - o_mean) / o_std).astype(np.float32)).to(dev)
    valid_t = torch.from_numpy(valid).to(dev)
    voiced_t = torch.from_numpy(voiced).to(dev)
    eye = torch.eye(S, device=dev)
    data["phrase_final"] = phrase_final_phones(data)
    smooth_lf0 = args.lf0 == "smooth" and nmsd > 0
    print("Tone (lf0): " + args.lf0)
    if smooth_lf0:
        # The error of lf0 gets its own weight: among all the coefficients of the spectrum
        # its few values would hardly influence the network.
        lf0_cols = np.zeros(D, dtype=bool)
        lf0_target = mean.copy()
        lf0_w = valid.astype(np.float32)
        for si in msd_streams:
            lo, hi = layout[si]
            n_static = streams[si]["vector_length"]
            lf0_cols[lo:hi] = True
            lf0_w[data["phrase_final"], :, lo:hi] *= args.lf0_final_weight
            m, w = continuous_lf0(dict(data, mean=mean), lo, n_static, is_speech, data["phrase_final"],
                                  args.lf0_fill_weight, args.lf0_final_weight)
            lf0_target[:, :, lo:lo + n_static] = m
            lf0_w[:, :, lo:lo + n_static] = w
            filled = (w > 0) & ~valid[:, :, lo:lo + n_static]
            print("  interpolated: %.1f %% of the states of speech; phrase ends: %.1f %% of phones"
                  % (100 * filled[is_speech].mean(), 100 * data["phrase_final"].mean()))
        lf0_target = ((lf0_target - o_mean) / o_std)[:, :, lf0_cols].astype(np.float32)
        lf0_y_t = torch.from_numpy(lf0_target).to(dev)
        lf0_w_t = torch.from_numpy(lf0_w[:, :, lf0_cols]).to(dev)
        lf0_cols_t = torch.from_numpy(np.nonzero(lf0_cols)[0]).to(dev)
        other_t = torch.from_numpy((~lf0_cols).astype(np.float32)).to(dev)
        del lf0_target, lf0_w
    if predict_var:
        # Targets in the normalized space of the means: variance / o_std^2.
        wvar_t = torch.from_numpy((data["wvar"] / (o_std.astype(np.float64) ** 2)).astype(np.float32)).to(dev)
        nfr_t = torch.from_numpy(data["nfr"].astype(np.float32)).to(dev)
        log_floor = float(np.log(args.var_floor))

    def ac_batch(idx, training):
        idx = torch.from_numpy(np.asarray(idx)).to(dev)
        pairs_ph = (tr_pt if training else va_pt)[idx // S]
        st = idx % S
        x = torch.cat([inputs(pairs_ph), eye[st]], dim=1)
        target = {"mean": mean_n[pairs_ph, st], "valid": valid_t[pairs_ph, st], "voiced": voiced_t[pairs_ph, st]}
        if predict_var:
            target["wvar"], target["nfr"] = wvar_t[pairs_ph, st], nfr_t[pairs_ph, st]
        if smooth_lf0:
            target["lf0"], target["lf0_w"] = lf0_y_t[pairs_ph, st], lf0_w_t[pairs_ph, st]
        return x, target

    bce = torch.nn.BCEWithLogitsLoss()

    def ac_loss(out, target):
        y, vf = target["mean"], target["voiced"]
        mf = target["valid"].float()
        mu = out[:, :D]
        mw = mf * other_t if smooth_lf0 else mf
        l = (((mu - y) ** 2) * mw).sum() / mw.sum().clamp(min=1)
        if smooth_lf0:
            # Huber: quadratic near the target, linear for large errors, which are mostly
            # errors of the f0 extraction. Twice the usual one, to match the squared error.
            e = torch.nn.functional.smooth_l1_loss(mu[:, lf0_cols_t], target["lf0"], reduction="none")
            l = l + args.lf0_weight * 2 * (e * target["lf0_w"]).sum() / target["lf0_w"].sum().clamp(min=1)
        if nmsd:
            l = l + args.vuv_weight * bce(out[:, D:D + nmsd], vf)
        if predict_var:
            # Gaussian negative log likelihood of the frames of the state, per frame,
            # with the mean held fixed: the variance covers the spread of the frames
            # around their own mean and the error of the predicted mean, as the
            # variance of a leaf of an HTS tree does. Weighted by the number of frames.
            wv, n = target["wvar"], target["nfr"]
            lv = out[:, D + nmsd:].clamp(min=log_floor, max=20.0)
            err = wv + (y - mu.detach()) ** 2
            w = n * mf
            nll = 0.5 * (lv + err * torch.exp(-lv))
            l = l + args.var_weight * (nll * w).sum() / w.sum().clamp(min=1)
        return l

    n_ac_out = D + nmsd + (D if predict_var else 0)
    ac_net = build_torch_net(torch, NF + S, args.hidden, args.layers, n_ac_out, args.dropout).to(dev)
    fit(torch, ac_net, ac_batch, len(tr_p) * S, len(va_p) * S, ac_loss, args, "acoustic")

    var_shift = np.zeros(D)
    if predict_var:
        # The variances were learned with dropout, from errors of the training data;
        # rescale them per dimension so that they match the errors of held-out data.
        num = torch.zeros(D, dtype=torch.float64, device=dev)
        den = torch.zeros(D, dtype=torch.float64, device=dev)
        ac_net.eval()
        with torch.no_grad():
            for i in range(0, len(va_p) * S, 4096):
                idx = np.arange(i, min(len(va_p) * S, i + 4096))
                x, target = ac_batch(idx, False)
                y, m, wv, n = target["mean"], target["valid"], target["wvar"], target["nfr"]
                out = ac_net(x)
                lv = out[:, D + nmsd:].clamp(min=log_floor, max=20.0)
                w = (n * m.float()).double()
                ratio = ((wv + (y - out[:, :D]) ** 2) * torch.exp(-lv)).double()
                num += (ratio * w).sum(0)
                den += w.sum(0)
        c = (num / den.clamp(min=1)).cpu().numpy()
        c = np.where(den.cpu().numpy() > 0, c, 1.0)
        var_shift = np.log(np.clip(c, 0.25, 4.0))
        print("Variance calibration (held-out error / predicted variance): median %.2f, range %.2f .. %.2f"
              % (np.median(c), c.min(), c.max()))

    # ---- variation
    # The network predicts averages, so its spectrum and tone move less than those of the
    # speaker: the voice sounds muffled and flat. Make every coefficient move more, around
    # its own mean, which stays the same.
    gain = np.ones(D, np.float32)
    centre = np.zeros(D, np.float32)
    shift = np.zeros(D, np.float32)
    if args.variation or args.lf0_variation:
        sel = va_p[is_speech[va_p]]
        pred = []
        ac_net.eval()
        with torch.no_grad():
            for i in range(0, len(sel), 1024):
                ph = torch.from_numpy(sel[i:i + 1024]).to(dev)
                pred.append(torch.stack([ac_net(torch.cat([inputs(ph), eye[s].expand(len(ph), S)], dim=1))[:, :D]
                                         for s in range(S)], dim=1).cpu().numpy())
        pred = np.concatenate(pred)
        for si, (lo, hi) in enumerate(layout):
            n_static = streams[si]["vector_length"]
            spectrum = si == 0 and n_static > 1
            if not spectrum and si not in msd_streams:
                continue
            for j in range(1 if spectrum else 0, n_static):
                ok = valid[sel][:, :, lo + j]
                if ok.sum() < 100:
                    continue
                y = (mean[sel][:, :, lo + j][ok] - o_mean[lo + j]) / o_std[lo + j]
                q = pred[:, :, lo + j][ok]
                lost = max(y.std() / max(q.std(), 1e-3), 1.0)
                if spectrum:
                    g = lost ** args.variation
                    if j > 1:
                        # what the postfilter of the engine already does
                        g /= 1 + args.beta
                    g = min(max(g, 1 / (1 + args.beta) if j > 1 else 1.0), 1.6)
                else:
                    g = min(1 + args.lf0_variation * (lost - 1), 1.6)
                # the same for the static value and its deltas
                cols = lo + j + n_static * np.arange(streams[si]["num_windows"])
                gain[cols] = g
                centre[lo + j] = q.mean()
            if spectrum:
                # a sharper spectrum is also louder, and the loudest sounds would be clipped
                q = pred[:, :, lo:lo + n_static].reshape(-1, n_static)
                c, g, st = centre[lo:lo + n_static], gain[lo:lo + n_static], o_std[lo:lo + n_static]
                mu = o_mean[lo:lo + n_static]
                louder = loudness_change(q * st + mu, (c + (q - c) * g) * st + mu)
                shift[lo] = -max(louder, 0.0)
                print("Loudness: %.1f dB louder after the correction, compensated" % (louder * 20 / math.log(10)))
            show = gain[lo + (1 if spectrum else 0):lo + n_static]
            print("Variation of %s: multiplied by %s" % (streams[si]["name"], " ".join("%.2f" % g for g in show)))

    # ---- export
    wt = rd.WEIGHT_TYPES[args.dtype]
    ac_in_mean = np.concatenate([in_mean, np.zeros(S, np.float32)])
    ac_in_scale = np.concatenate([in_scale, np.ones(S, np.float32)])
    full_mean = [o_mean + o_std * centre * (1 - gain) + shift, np.zeros(nmsd, np.float32)]
    full_std = [o_std * gain, np.ones(nmsd, np.float32)]
    # variance floor, as in HTS: a fraction of the global variance of every dimension
    floors = args.var_floor * np.maximum(glob_var, 1e-8)
    if predict_var:
        # the network predicts log(variance / o_std^2); the output layer adds log(o_std^2)
        full_mean.append((2.0 * np.log(o_std.astype(np.float64)) + var_shift).astype(np.float32))
        full_std.append(np.ones(D, np.float32))
        # the floors are applied to the normalized output, so they are exactly these
        floors = args.var_floor * (o_std.astype(np.float64) ** 2)
        variances = np.tile(floors[None, :], (S, 1))
        version = 2
    else:
        variances = np.maximum(data["variances"].astype(np.float64), floors[None, :])
        version = 1
    full_mean = np.concatenate(full_mean)
    full_std = np.concatenate(full_std)
    variances = np.maximum(variances, 1e-8).astype(np.float32)
    dur_var = np.maximum(dur[tr_p].var(0), 1e-3)

    def export(weight_type):
        return rd.Model(S,
                        [{k: s[k] for k in ("vector_length", "num_windows", "is_msd")} for s in streams],
                        meta["leading"], meta["suffixes"], meta["questions"], meta["numeric"],
                        to_rd_network(dur_net.cpu(), in_mean, in_scale, d_mean, d_std, weight_type),
                        dur_var,
                        to_rd_network(ac_net.cpu(), ac_in_mean, ac_in_scale, full_mean, full_std, weight_type),
                        variances, version=version)

    model = export(wt)
    rd.save_model(model, args.out)
    print("Written %s (%d bytes, %s weights)" % (args.out, os.path.getsize(args.out), args.dtype))
    # re-read the file, to evaluate exactly what the engine will use
    model = rd.load_model(args.out)

    eval_idx = va_p[:args.eval_phones] if args.eval_phones else va_p
    report = {"valid_phones": int(len(eval_idx)), "weights": args.dtype,
              "variances": "predicted" if predict_var else "fixed", "lf0": args.lf0}
    report["exported"] = evaluate(model, data, eval_idx, layout, msd_streams, meta["frame_ms"])
    if wt != rd.W_F32:
        report["float32"] = evaluate(export(rd.W_F32), data, eval_idx, layout, msd_streams, meta["frame_ms"])
    report["baseline_mean_predictor"] = baseline(data, tr_p, eval_idx, layout, msd_streams, meta)
    rep_path = os.path.splitext(args.out)[0] + ".report.json"
    with open(rep_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    print("Written " + rep_path)

    # test vectors for RHVoice-dnn-tool check
    tv_path = os.path.splitext(args.out)[0] + ".testvectors.txt"
    labels = [str(data["distinct"][data["phone_feat"][p]]) for p in eval_idx[:30]]
    lab_path = os.path.splitext(args.out)[0] + ".test.lab"
    with open(lab_path, "w", encoding="utf-8", newline="\n") as f:
        for lab in labels:
            f.write(lab + "\n")
    ns = argparse.Namespace(model=args.out, labels=lab_path, out=tv_path, max=0)
    rd.make_testvectors(ns)


def baseline(data, tr_p, idx, layout, msd_streams, meta):
    """Errors of a trivial predictor (global means), to put the numbers in context."""
    S = meta["num_states"]
    mean, valid = data["mean"], data["valid"]
    res = {}
    dur = data["dur"]
    res["dur_rmse_ms_per_phone"] = float(np.sqrt(np.mean((dur[tr_p].sum(1).mean() - dur[idx].sum(1)) ** 2)) * meta["frame_ms"])
    lo, hi = layout[0]
    n = meta["streams"][0]["vector_length"]
    tm, tv = mean[tr_p], valid[tr_p]
    m = np.array([tm[:, s, lo:lo + n][tv[:, s, lo:lo + n].all(-1)].mean(0) for s in range(S)])
    e = mean[idx][:, :, lo + 1:lo + n] - m[None, :, 1:]
    ok = valid[idx][:, :, lo + 1:lo + n].all(-1)
    res["mgc_state_mcd_db"] = float((10.0 / math.log(10)) * np.mean(np.sqrt(2 * (e ** 2).sum(-1)[ok])))
    for si in msd_streams:
        lo = layout[si][0]
        e = mean[idx][:, :, lo] - tm[:, :, lo][tv[:, :, lo]].mean()
        res["lf0_rmse_cents"] = float(np.sqrt(np.mean(e[valid[idx][:, :, lo]] ** 2)) * 1200 / math.log(2))
    return res


def make_parser():
    parser = argparse.ArgumentParser(description="Train an RHVoice state-level DNN model")
    sub = parser.add_subparsers(dest="command")
    sub.required = True

    p = sub.add_parser("prepare", help="compute features and targets")
    p.add_argument("--voice", required=True, help=".htsvoice / voice.data of the trained HTS voice")
    p.add_argument("--questions", required=True, help="questions .hed file")
    p.add_argument("--labelling", required=True, help="labelling.xml of the language")
    p.add_argument("--align-dir", required=True, help="state-level alignments (HSMMAlign -f)")
    p.add_argument("--cmp-dir", required=True, help="HTK feature files used for HTS training")
    p.add_argument("--out", required=True, help="output .npz")
    p.add_argument("--no-numeric", dest="numeric", action="store_false")
    p.add_argument("--jobs", type=int, default=0)
    p.set_defaults(func=prepare)

    p = sub.add_parser("train", help="train and export dnn.data")
    p.add_argument("--data", required=True, help=".npz from prepare")
    p.add_argument("--out", required=True, help="output dnn.data")
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--dur-hidden", type=int, default=256)
    p.add_argument("--dur-layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--dtype", choices=sorted(rd.WEIGHT_TYPES), default="int8")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-6)
    p.add_argument("--vuv-weight", type=float, default=1.0)
    p.add_argument("--var-floor", type=float, default=0.01)
    p.add_argument("--variances", choices=["predicted", "fixed"], default="predicted",
                   help="predicted: the network predicts the variances (dnn.data version 2); "
                        "fixed: one table per state (version 1)")
    p.add_argument("--var-weight", type=float, default=0.5, help="weight of the variance loss")
    p.add_argument("--tempo", choices=["even", "original"], default="even",
                   help="even: remove the differences of speaking rate between the utterances and "
                        "keep long pauses from dominating the training of durations; "
                        "original: learn the durations as recorded")
    p.add_argument("--dur-phone-weight", type=float, default=1.0,
                   help="weight of the error of the duration of whole phones")
    p.add_argument("--vowels", choices=["voiced", "original"], default="voiced",
                   help="voiced: vowels whispered by the speaker are learned as voiced (needs --phonemes); "
                        "original: as recorded")
    p.add_argument("--lf0", choices=["smooth", "original"], default="smooth",
                   help="smooth: learn a continuous f0 contour, with its own weight in the training; "
                        "original: f0 of voiced states only, weighted as any other coefficient")
    p.add_argument("--lf0-level", choices=["even", "original"], default="even",
                   help="even: remove the differences of average pitch between the utterances; "
                        "original: as recorded")
    p.add_argument("--lf0-weight", type=float, default=0.1, help="weight of the f0 loss (smooth)")
    p.add_argument("--lf0-fill-weight", type=float, default=0.3, help="weight of interpolated f0 (smooth)")
    p.add_argument("--lf0-final-weight", type=float, default=2.0,
                   help="weight of f0 in the last syllable of a phrase (smooth)")
    p.add_argument("--variation", type=float, default=1.0,
                   help="how much of the variation of the spectrum, lost by averaging, is restored (0 .. 1)")
    p.add_argument("--lf0-variation", type=float, default=0.3,
                   help="how much of the lost variation of f0 is restored (0 .. 1)")
    p.add_argument("--beta", type=float, default=0.4,
                   help="beta (postfilter) in voice.params; --variation takes it into account")
    p.add_argument("--phonemes", help="phonemes.xml of the language")
    p.add_argument("--valid-every", type=int, default=20, help="every n-th utterance is held out")
    p.add_argument("--eval-phones", type=int, default=5000)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.set_defaults(func=train)
    return parser


def default_train_args(data, out, **overrides):
    """The arguments of the train command, with the command line defaults."""
    args = make_parser().parse_args(["train", "--data", data, "--out", out])
    for k, v in overrides.items():
        if not hasattr(args, k):
            raise KeyError(k)
        setattr(args, k, v)
    return args


def main():
    args = make_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
