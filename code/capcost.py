# PLAIN-LANGUAGE NOTE: EARLIER STUDY (vLLM 0.32, A10G/L4 GPUs), kept for the paper's older-engine section; the main study uses the files ending in 2/3/34. Measures start-up cost (capture time, graph memory, KV size) of a capture set.
"""Startup cost of a capture set: capture seconds, graph GiB, KV blocks."""
import argparse, json, os, re, sys, time
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
from vllm import LLM
ap = argparse.ArgumentParser()
ap.add_argument("--model"); ap.add_argument("--sizes"); ap.add_argument("--tag"); ap.add_argument("--out")
ap.add_argument("--gpu-util", type=float, default=0.9)
a = ap.parse_args()
comp = {"cudagraph_mode": "NONE"} if a.sizes == "eager" else {"cudagraph_capture_sizes": [int(x) for x in a.sizes.split(",")]}
t0 = time.time()
llm = LLM(model=a.model, max_num_seqs=256, max_num_batched_tokens=2048, max_model_len=4096,
          gpu_memory_utilization=a.gpu_util, enable_prefix_caching=False, compilation_config=comp, seed=0)
init = time.time() - t0
core = llm.llm_engine.engine_core.engine_core
res = dict(model=a.model, tag=a.tag, sizes=a.sizes, init_s=init, blocks=core.vllm_config.cache_config.num_gpu_blocks)
with open(a.out, "a") as f:
    f.write(json.dumps(res) + "\n")
print("CAPCOST", json.dumps(res))
