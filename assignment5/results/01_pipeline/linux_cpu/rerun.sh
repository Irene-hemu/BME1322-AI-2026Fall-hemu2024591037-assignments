#!/bin/bash
# From repository root, use the cp312 CPU environment listed in versions.txt.
# Pass a fresh destination. CPU affinities are WSL guest CPU IDs on the local i9.
set -euo pipefail
dest=${1:?provide a new output directory}
data=${ASSIGNMENT5_DATA:?set ASSIGNMENT5_DATA to the npz file}
mkdir "$dest"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1
train_seed() {
  local s=$1
  for m in mlp cnn vit; do
    key=${m}_s$s
    taskset -c "$2" python -Bu assignment5/train.py --model "$m" --seed "$s" --threads 6 --data "$data" --out "$dest/$key" >"$dest/$key.log" 2>&1
  done
}
train_seed 2 0,2,4,6,8,10,12,14 &
a=$!
train_seed 0 16-23 &
b=$!
train_seed 1 24-31 &
c=$!
wait $a; wait $b; wait $c
