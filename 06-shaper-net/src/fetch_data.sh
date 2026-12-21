#!/bin/bash
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Download the public datasets used for training / evaluation into data/.
set -euo pipefail
cd "$(dirname "$0")/../data"
hf=https://huggingface.co/datasets
get() { [ -s "$1" ] || curl -sL --fail -m 600 -o "$1" "$2"; }
get glue_sst2_train.parquet      $hf/stanfordnlp/sst2/resolve/main/data/train-00000-of-00001.parquet
get glue_sst2_validation.parquet $hf/stanfordnlp/sst2/resolve/main/data/validation-00000-of-00001.parquet
for s in train dev test; do get setfit_sst2_$s.jsonl $hf/SetFit/sst2/resolve/main/$s.jsonl; done
for s in train test unsupervised; do get imdb_$s.parquet $hf/stanfordnlp/imdb/resolve/main/plain_text/$s-00000-of-00001.parquet; done
ls -la
