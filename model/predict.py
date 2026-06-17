#!/usr/bin/env python3
"""
GNN4siRNA Command-Line Inference Tool

Predict siRNA-mRNA binding efficacy from nucleotide sequences.

Requires:
  - A trained model (run train.py first → model/saved_model/)
  - Preprocessed training data (paths configured in model/params.py)
  - ViennaRNA/RNAup for full thermodynamic features (optional, falls back silently)

Usage:
  python predict.py --siRNA AUCGACUUGACUGACUGAUC --mRNA AUGGCCGCCGUGGCC...
  python predict.py --csv pairs.csv --weights saved_model
"""

import argparse
import json
import os
import subprocess
import sys
import warnings

import numpy as np
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import tensorflow as tf

tf.get_logger().setLevel("ERROR")

# Ensure CPU-only if no GPU available (inference rarely needs GPU)
gpus = tf.config.list_physical_devices("GPU")
if not gpus:
    tf.config.set_visible_devices([], "GPU")

import params as train_params
import stellargraph as StellarGraph
from stellargraph.mapper import HinSAGENodeGenerator
from stellargraph.layer import HinSAGE
from tensorflow.keras import layers, Model, optimizers

# ---------------------------------------------------------------------------
# k-mer featurization (k=3 for siRNA → 64-dim; k=4 for mRNA → 256-dim)
# ---------------------------------------------------------------------------

class KmerFeaturizer:
    def __init__(self, k):
        self.k = k
        self.letters = ["A", "T", "C", "G"]
        self.multiply_by = 4 ** np.arange(k - 1, -1, -1)
        self.n = 4 ** k

    def featurize(self, seq, count=False):
        seq = seq.upper().replace("U", "T")
        n_kmers = len(seq) - self.k + 1
        feature = np.zeros(self.n)
        for i in range(n_kmers):
            kmer = seq[i:i + self.k]
            if all(c in self.letters for c in kmer):
                digits = np.array([self.letters.index(c) for c in kmer])
                idx = int((digits * self.multiply_by).sum())
                feature[idx] += 1
        if not count and n_kmers > 0:
            feature /= n_kmers
        return feature


# ---------------------------------------------------------------------------
# Thermodynamic features (18 dimer values + sum + 3 RNAup values = 22-dim)
# ---------------------------------------------------------------------------

DIMER_ENERGIES = {
    "AA": -0.93, "UU": -0.93,
    "AU": -1.10,
    "UA": -1.33,
    "CU": -2.08, "AG": -2.08,
    "CA": -2.11, "UG": -2.11,
    "GU": -2.24, "AC": -2.24,
    "GA": -2.35, "UC": -2.35,
    "CG": -2.36,
    "GG": -3.26, "CC": -3.26,
    "GC": -3.42,
}


def compute_dimer_features(sirna_seq):
    seq = sirna_seq.upper().replace("T", "U")[:19]
    if len(seq) < 19:
        raise ValueError(
            f"siRNA must be >=19 nt, got {len(seq)}"
        )
    dimers = [DIMER_ENERGIES.get(seq[i:i + 2], 0.0) for i in range(18)]
    total = sum(dimers) + 4.09 + 0.43
    return dimers + [total]


def compute_rnaup_features(sirna_seq, mrna_seq):
    sirna_rna = sirna_seq.upper().replace("T", "U")
    mrna_rna = mrna_seq.upper().replace("T", "U")
    rev_map = str.maketrans("ACGU", "UGCA")
    sirna_rev = sirna_rna[::-1].translate(rev_map)
    inp = mrna_rna + "\n" + sirna_rev

    try:
        proc = subprocess.Popen(
            ["RNAup", "-b", "-d2", "--noLP", "-c", "'S'"],
            stdout=subprocess.PIPE, stdin=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        outs, _ = proc.communicate(input=inp.encode(), timeout=30)
        text = outs.decode()
        start = text.find(" (")
        end = text.rfind(")\n")
        if start == -1 or end == -1:
            return [0.0, 0.0, 0.0]
        s = text[start + 2:end].replace("=", "").replace("+", "")
        vals = list(map(float, s.split()))
        return [vals[0], vals[2], vals[3]]
    except Exception:
        return [0.0, 0.0, 0.0]


# ---------------------------------------------------------------------------
# Graph construction (training data + one query pair)
# ---------------------------------------------------------------------------

def compute_features_for_pair(sirna_seq, mrna_seq, use_rnaup=True):
    """Compute all 3 feature groups for a new siRNA-mRNA pair."""
    k3 = KmerFeaturizer(3)
    k4 = KmerFeaturizer(4)
    sirna_kmer = k3.featurize(sirna_seq, count=True)
    mrna_kmer = k4.featurize(mrna_seq, count=True)
    dimer_feats = compute_dimer_features(sirna_seq)
    rnaup_feats = compute_rnaup_features(sirna_seq, mrna_seq) if use_rnaup else [0.0, 0.0, 0.0]
    thermo_feats = dimer_feats + rnaup_feats
    return {"sirna_kmer": sirna_kmer, "mrna_kmer": mrna_kmer, "thermo": thermo_feats}


def build_graph(extra_sirna=None, extra_mrna=None, extra_interaction=None):
    """Build StellarGraph from training data + optional extra pair."""
    # Training data
    sirna_pd = pd.read_csv(train_params.sirna_kmer_file, header=None).set_index(0)
    mrna_pd = pd.read_csv(train_params.mrna_kmer_file, header=None).set_index(0)
    thermo_pd = pd.read_csv(train_params.sirna_target_thermo_file, header=None)
    thermo_pd.rename(columns={0: "source", 1: "target"}, inplace=True)

    # Add query pair if provided
    if extra_sirna is not None:
        new_sirna = pd.DataFrame(
            [extra_sirna["feat"]],
            index=[extra_sirna["id"]],
            columns=sirna_pd.columns,
            dtype=sirna_pd.dtypes.iloc[0],
        )
        sirna_pd = pd.concat([sirna_pd, new_sirna])

    if extra_mrna is not None:
        new_mrna = pd.DataFrame(
            [extra_mrna["feat"]],
            index=[extra_mrna["id"]],
            columns=mrna_pd.columns,
            dtype=mrna_pd.dtypes.iloc[0],
        )
        mrna_pd = pd.concat([mrna_pd, new_mrna])

    if extra_interaction is not None:
        new_thermo_row = pd.DataFrame(
            [[extra_interaction["sirna_id"], extra_interaction["mrna_id"]]
             + list(extra_interaction["feat"])],
            columns=thermo_pd.columns,
        )
        thermo_pd = pd.concat([thermo_pd, new_thermo_row], ignore_index=True)

    # Interaction nodes
    interaction_pd = thermo_pd.drop(["source", "target"], axis=1)
    interaction_pd.index = thermo_pd["source"].astype(str) + "_" + thermo_pd["target"]

    # Edges
    e1 = pd.DataFrame({
        "source": list(interaction_pd.index),
        "target": thermo_pd["source"].astype(str),
    })
    e2 = pd.DataFrame({
        "source": list(interaction_pd.index),
        "target": thermo_pd["target"].astype(str),
    })
    all_edges = pd.concat([e1, e2], ignore_index=True)

    G = StellarGraph.StellarGraph(
        {"siRNA": sirna_pd, "mRNA": mrna_pd, "interaction": interaction_pd},
        edges=all_edges, source_column="source", target_column="target",
    )
    return G


# ---------------------------------------------------------------------------
# Main inference
# ---------------------------------------------------------------------------

def predict(sirna_seq, mrna_seq, weights_dir=None,
            use_rnaup=True, verbose=True):
    if weights_dir is None:
        weights_dir = os.path.join(SCRIPT_DIR, "saved_model")
    meta_path = os.path.join(weights_dir, "metadata.json")
    weights_path = os.path.join(weights_dir, "gnn4sirna_weights.h5")

    if not os.path.exists(weights_path):
        raise FileNotFoundError(
            f"Model weights not found at {weights_path}. Run train.py first."
        )
    with open(meta_path) as f:
        meta = json.load(f)

    # Compute features
    feats = compute_features_for_pair(sirna_seq, mrna_seq, use_rnaup)

    sirna_id = "__query_sirna__"
    mrna_id = "__query_mrna__"
    interaction_id = f"{sirna_id}_{mrna_id}"

    if verbose:
        print(f"siRNA: {sirna_seq}")
        print(f"mRNA:  {mrna_seq}")

    # Build graph with new pair
    G = build_graph(
        extra_sirna={"id": sirna_id, "feat": feats["sirna_kmer"]},
        extra_mrna={"id": mrna_id, "feat": feats["mrna_kmer"]},
        extra_interaction={
            "sirna_id": sirna_id,
            "mrna_id": mrna_id,
            "feat": feats["thermo"],
        },
    )

    # Rebuild model architecture and load weights
    batch_size = meta["batch_size"]
    hop_samples = meta["hop_samples"]
    hinsage_layer_sizes = meta["hinsage_layer_sizes"]
    dropout = meta["dropout"]

    generator = HinSAGENodeGenerator(G, batch_size, hop_samples, head_node_type="interaction")
    hinsage = HinSAGE(
        layer_sizes=hinsage_layer_sizes, generator=generator,
        bias=True, dropout=dropout,
    )
    x_inp, x_out = hinsage.in_out_tensors()
    pred_layer = layers.Dense(units=1)(x_out)
    model = Model(inputs=x_inp, outputs=pred_layer)
    model.compile(optimizer=optimizers.Adam(learning_rate=1e-3), loss="mse")
    model.load_weights(weights_path)

    # Predict
    test_gen = generator.flow([interaction_id], targets=[0.0], shuffle=False)
    pred = model.predict(test_gen, verbose=0)
    value = float(pred.flatten()[0])
    return value


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="GNN4siRNA – Predict siRNA-mRNA binding efficacy"
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--siRNA", help="siRNA sequence (requires --mRNA)")
    group.add_argument("--csv", help="CSV with columns: sirna_sequence, mrna_sequence")

    parser.add_argument("--mRNA", help="mRNA target sequence")
    parser.add_argument("--weights", default=None,
                        help="Directory with saved model weights (default: model/saved_model/)")
    parser.add_argument("--quiet", action="store_true", help="Suppress progress output")
    parser.add_argument("--no-rnaup", action="store_true",
                        help="Skip RNAup (use zeros for folding features)")

    args = parser.parse_args()

    if args.siRNA and not args.mRNA:
        parser.error("--siRNA requires --mRNA")
    if args.mRNA and not args.siRNA:
        parser.error("--mRNA requires --siRNA")

    use_rnaup = not args.no_rnaup
    verbose = not args.quiet

    if args.siRNA:
        pairs = [(args.siRNA.strip(), args.mRNA.strip())]
    else:
        df = pd.read_csv(args.csv)
        pairs = list(zip(df.iloc[:, 0].astype(str).str.strip(),
                         df.iloc[:, 1].astype(str).str.strip()))

    results = []
    for i, (sirna, mrna) in enumerate(pairs):
        if verbose:
            print(f"\n--- Pair {i + 1}/{len(pairs)} ---")
        try:
            val = predict(sirna, mrna, args.weights, use_rnaup, verbose)
            results.append({
                "siRNA": sirna, "mRNA": mrna,
                "predicted_efficacy": round(val, 6),
            })
            if verbose:
                print(f"Predicted efficacy: {val:.6f}")
        except Exception as e:
            results.append({
                "siRNA": sirna, "mRNA": mrna,
                "predicted_efficacy": None, "error": str(e),
            })
            if verbose:
                print(f"Error: {e}")

    if not verbose:
        out = results if len(results) > 1 else results[0]
        print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
