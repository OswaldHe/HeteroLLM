#!/bin/bash
# GPU-centric baseline of every library workload on one MI210: latency of each
# native HIP stage and measured energy per call (tools/profile_pipeline.py
# --energy), one ProfileDB JSON per workload in profiles/measured/<name>.mi210.json.
# Run inside a GPU allocation from toolchain/ after `make HIP=1 python`:
#   srun --jobid=<gpu job> --overlap bash tools/gpu_profile.sh
set -o pipefail
PY=${PY:-$HOME/miniconda3/bin/python}
OUT=${OUT:-python/heterollm/profiles/measured}
E=${ENERGY_SECONDS:-5}
run() {  # name, params, sweep, [extra args]
  local name=${1%%.x} out=$OUT/${1%%.x}.mi210.json; shift
  [ -n "$ONLY" ] && [[ " $ONLY " != *" $name "* ]] && return  # ONLY="a b": just these profiles
  local pipe=${name%_int}
  $PY tools/profile_pipeline.py --pipeline "$pipe" --param "$1" --devices dense=hip --plans dense \
      --sweep "$2" --repeat 10 --energy "$E" --out "$out" "${@:3}" || echo "FAILED: $name"
}
date
run dsa           d_latent=512,d_index=128,index_heads=64,heads=16,top_k=2048 seq_len=8192,32768,131072,524288 --env batch=1
run lserve        head_dim=128,page_size=16,top_k=64 seq_len=16384,65536,262144,1048576
run seer_topk     head_dim=128,d_gate=128,block_size=64,top_k=32 seq_len=16384,65536,262144
run seer_threshold head_dim=128,d_gate=128,block_size=64,threshold=0.004 seq_len=16384,65536,262144
run seer_topk_int.x      head_dim=128,d_gate=128,block_size=64,top_k=32,variant=int seq_len=16384,65536,262144
run seer_threshold_int.x head_dim=128,d_gate=128,block_size=64,variant=int,int_threshold=2000 seq_len=16384,65536,262144
run bm25_rag      top_k=16 num_docs=100000,1000000,4000000 --memory-repeat 1
run bm25_rerank   top_k=32,rerank_keep=4 num_docs=100000,1000000 --memory-repeat 1
run hmt           d_model=4096,d_key=128,segment_len=512 num_memories=1024,8192,65536
run engram        variant=deepseek tokens=16,128,1024 --memory-repeat 1
run moe           resident=32 tokens=1,16,128,512 --memory-repeat 1
date
