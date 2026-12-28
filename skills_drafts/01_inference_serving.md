# Skill draft: area 1, inference and serving

## When to use this area

Use this area when someone asks how a language model is served quickly and cheaply.
It is the right place for questions about the KV cache, batching, speculative decoding, quantization, llama.cpp and the way latency and throughput are measured.

## Exact commands

Run these commands from the folder `01_inference_serving`.

```bash
python ../tools/download_models.py           # Downloads the models once, while you are online.
bash ../tools/get_llamacpp.sh                # Downloads the ready-made llama-server and llama-bench programs.
python kv_cache_demo.py                      # Checks exactness, speed and the memory formula of the KV cache.
python bench_hf.py --batch-sizes 1 2 4 8     # Measures static batching with Hugging Face.
python bench_llamacpp.py                     # Sweeps the quantization levels of a GGUF model.
python quant_from_scratch.py                 # Rounds weights to fewer bits and measures the damage.
python speculative_demo.py                   # Runs speculative decoding with two real models.
python batching_sim.py                       # Simulates static against continuous batching.
./serve_llamacpp.sh q4_k_m 8080 4 &          # Starts the server with 4 parallel slots.
python bench_serving.py --concurrency 1 2 4  # Measures the server with 1, 2 and 4 clients.
./run_area1.sh                               # Runs everything in the order used for RESULTS.md (6 to 10 minutes).
```

## Known traps and gotchas

- Transformers 5.24.0 renamed the model argument `past_key_values` to `cache`. The old name still runs, but Python prints a FutureWarning, and the old name will be removed in version 5.40.0. Older 5.x versions still need `past_key_values`. If you pass `cache` to those older versions, the Llama-style models in this area accept the extra word and then ignore it, so the cache stays empty. The helper `cache_argument_name` in `common/hf_compat.py` checks the installed version and returns the name that works. `kv_cache_demo.py` and `tests/test_kv_cache.py` use that helper.
- The built-in server of llama-cpp-python failed under concurrent streaming. With 4 clients, 7 of 8 requests returned no tokens in all 3 trials. Use the official `llama-server` program for serving tests, and run `run_llamacpp_python_server_check.sh` only to reproduce the problem.
- The llama-cpp-python wheel is much slower than the upstream `llama-bench` program for the same model, because the two use different llama.cpp builds. Never compare absolute numbers between the two tools.
- Speculative decoding in Hugging Face was slower than normal decoding on the CPU (0.73 times), because a 135M helper model is not cheap enough compared with a 360M target. Do not expect a speed-up unless the helper is at least about ten times cheaper.
- The perplexity of the fp16 GGUF file differs from the Hugging Face fp32 perplexity by about 1.4 percent, and we do not know why. The perplexity uses only 2,044 tokens, so small differences between neighbouring rows may be noise.
- The script `quant_from_scratch.py` only simulates quantization, which means it measures the loss of quality but saves no memory and gains no speed.
- The script `serve_llamacpp.sh` needs the programs in `.bin`, so run `tools/get_llamacpp.sh` first. The prebuilt programs are for Linux on x86-64 only.
- vLLM v0.36.0 builds its wheels for Python 3.11 or newer. A wheel is a prebuilt package that pip downloads. The wheel files use the tag `cp311-abi3`, which means they are meant for Python 3.11 and later. The untested area 1 cloud scripts therefore need Python 3.11 or newer if you install that vLLM release. The same release deprecates `LLM(chat_template=...)`, which means that call still works but vLLM now asks you to use `ChatTemplateConfig` instead. This toolkit does not use `LLM(chat_template=...)` today, so nothing breaks. This is a warning for future code. The release notes are at <https://github.com/vllm-project/vllm/releases/tag/v0.36.0>.
- The UNTESTED cloud scripts `vllm_serve.sh`, `vllm_serve_speculative.sh` and `vllm_quantized.sh` pass `--gpu-memory-utilization 0.90`. That flag tells vLLM to use 90 percent of the GPU memory for the model weights (the numbers the model learned) and the KV cache (the memory of earlier words), and to leave 10 percent free. On vLLM 0.34 or newer this turns off part of the new automatic KV cache sizing, which otherwise uses the memory that is free after startup, and it prints a startup warning when the held-back part is 1 GiB or more (about 1 gigabyte). Delete the flag when the GPU is used only by this server, so the cache can be bigger. Keep 0.90 when the GPU is shared with other programs, or when vLLM serves weights to a TRL training run. TRL is the Hugging Face library that trains models, and its 1.19.0 notes say the new default of 1.0 runs out of memory the first time training copies new weights onto the server. On vLLM older than 0.34, 0.90 is the normal recommendation. Nothing here has run on a GPU. The same explanation is in the section "GPU memory use" of `01_inference_serving/cloud/README.md`. The vLLM 0.34.0 notes are at <https://github.com/vllm-project/vllm/releases/tag/v0.34.0> and the TRL 1.19.0 notes are at <https://github.com/huggingface/trl/releases/tag/v1.19.0>.

## General traps that apply to every area

- Run every command inside the project's virtual environment, which you turn on with `source .venv/bin/activate` from the project folder.
- Run `python tools/download_models.py` once while you are online, and then set `export HF_HUB_OFFLINE=1` to work offline.
- The tests set the variable `AIETK_TEST_MODE`, which sends every results file to a temporary folder. This protects the real results from being overwritten, so do not be surprised that a test run leaves `results/` unchanged.
- Timings come from a shared virtual machine with 8 CPU cores, so they are noisy. Compare ratios and confidence intervals and do not quote single absolute numbers.
- Nothing has been run on a GPU, on Windows or on macOS. Treat the cloud scripts and the setup scripts for those systems as UNTESTED.
