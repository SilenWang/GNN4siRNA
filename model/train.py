#!/usr/bin/env python3
"""Train GNN4siRNA on all data and save model weights for inference."""

import os
import json
import sys
import params

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

import tensorflow as tf

if params.device == "gpu":
    gpus = tf.config.list_physical_devices("GPU")
    if not gpus:
        raise RuntimeError("GPU device requested but no GPU available")
    tf.config.set_visible_devices(gpus[0], "GPU")
else:
    tf.config.set_visible_devices([], "GPU")

import stellargraph as StellarGraph
import pandas as pd
import numpy as np
from stellargraph.mapper import HinSAGENodeGenerator
from stellargraph.layer import HinSAGE
from tensorflow.keras import layers, Model, optimizers
from tensorflow.keras.callbacks import EarlyStopping

# Load data
sirna_pd = pd.read_csv(params.sirna_kmer_file, header=None).set_index(0)
mrna_pd = pd.read_csv(params.mrna_kmer_file, header=None).set_index(0)
thermo_pd = pd.read_csv(params.sirna_target_thermo_file, header=None)
thermo_pd.rename(columns={0: "source", 1: "target"}, inplace=True)

# Build interaction nodes
interaction_pd = thermo_pd.drop(["source", "target"], axis=1)
interaction_pd.index = thermo_pd["source"].astype(str) + "_" + thermo_pd["target"]

# Edges (interaction -> siRNA and interaction -> mRNA)
edges1 = pd.DataFrame({
    "source": list(interaction_pd.index),
    "target": thermo_pd["source"].astype(str),
})
edges2 = pd.DataFrame({
    "source": list(interaction_pd.index),
    "target": thermo_pd["target"].astype(str),
})
all_edges = pd.concat([edges1, edges2], ignore_index=True)

# Labels
efficacy = pd.read_csv(params.sirna_efficacy_file)
label_series = pd.Series(efficacy["efficacy"].values, index=interaction_pd.index)

# Build graph
G = StellarGraph.StellarGraph(
    {"siRNA": sirna_pd, "mRNA": mrna_pd, "interaction": interaction_pd},
    edges=all_edges, source_column="source", target_column="target",
)

# Model parameters
batch_size = params.batch_size
epochs = params.epochs
hinsage_layer_sizes = params.hinsage_layer_sizes
hop_samples = params.hop_samples
dropout = params.dropout
lr = params.lr
loss = params.loss

# Create generator and train on ALL data
generator = HinSAGENodeGenerator(G, batch_size, hop_samples, head_node_type="interaction")
train_gen = generator.flow(label_series.index, label_series, shuffle=True)

hinsage = HinSAGE(
    layer_sizes=hinsage_layer_sizes, generator=generator, bias=True, dropout=dropout,
)
x_inp, x_out = hinsage.in_out_tensors()
prediction = layers.Dense(units=1)(x_out)
model = Model(inputs=x_inp, outputs=prediction)
model.compile(optimizer=optimizers.Adam(learning_rate=lr), loss=loss)

early_stop = EarlyStopping(monitor="loss", patience=10, restore_best_weights=True)
history = model.fit(
    train_gen, epochs=epochs, verbose=2, shuffle=False,
    callbacks=[early_stop],
)

# Save model weights and metadata
save_dir = os.path.join(SCRIPT_DIR, "saved_model")
os.makedirs(save_dir, exist_ok=True)
model.save_weights(os.path.join(save_dir, "gnn4sirna_weights.h5"))

metadata = {
    "hinsage_layer_sizes": hinsage_layer_sizes,
    "hop_samples": hop_samples,
    "dropout": dropout,
    "batch_size": batch_size,
    "sirna_kmer_file": params.sirna_kmer_file,
    "mrna_kmer_file": params.mrna_kmer_file,
    "thermo_file": params.sirna_target_thermo_file,
    "efficacy_file": params.sirna_efficacy_file,
    "sirna_feature_dim": sirna_pd.shape[1],
    "mrna_feature_dim": mrna_pd.shape[1],
    "thermo_feature_dim": interaction_pd.shape[1],
}
with open(os.path.join(save_dir, "metadata.json"), "w") as f:
    json.dump(metadata, f, indent=2)

np.save(os.path.join(save_dir, "interaction_index.npy"), label_series.index.to_numpy())

print(f"Model weights saved to {os.path.join(save_dir, 'gnn4sirna_weights.h5')}")
print(f"Training loss: {history.history['loss'][-1]:.6f}")
