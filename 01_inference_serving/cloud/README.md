# Area 1 cloud path: serving with vLLM (UNTESTED)

This folder shows how to run the serving experiments of area 1 on a computer with an NVIDIA GPU.
Nothing in this folder has been run, because the computer where the toolkit was built has no GPU.
The vLLM flags were compared with the official documentation, but they were never executed.

These are the documents we used to check the flags:

- The vLLM command line reference is at <https://docs.vllm.ai/en/latest/cli/serve/>.
- The page about speculative decoding is at <https://docs.vllm.ai/en/latest/features/speculative_decoding/>.
- The page about the OpenAI-compatible server is at <https://docs.vllm.ai/en/latest/serving/openai_compatible_server/>.

The folder contains four scripts:

- The script `vllm_serve.sh` starts a vLLM server that uses tensor parallelism and prefix caching.
- The script `vllm_serve_speculative.sh` starts a server that uses a draft model or an n-gram method for speculative decoding.
- The script `vllm_quantized.sh` starts a server for a model that was already quantized with AWQ, GPTQ or FP8.
- The script `bench_cloud.sh` runs the same `bench_serving.py` client that we used on the laptop, this time against vLLM.

If one of the scripts fails, trust the output of `vllm serve --help` on your installed version more than these templates.

## GPU memory use

The flag `--gpu-memory-utilization` tells vLLM how much of the GPU memory it may use.
That memory holds the model weights, which are the numbers the model learned, and the KV cache, which is the memory of earlier words.
A bigger KV cache lets the server hold more text at once.
The scripts `vllm_serve.sh`, `vllm_serve_speculative.sh` and `vllm_quantized.sh` pass `--gpu-memory-utilization 0.90`.
A value of 0.90 means vLLM may use 90 percent of the GPU memory and must leave the other 10 percent free.
These scripts are UNTESTED, because nothing in this folder has been run on a GPU.

On an NVIDIA GPU, vLLM 0.34.0 (released on 16 November 2026) sizes the KV cache from the memory that is really free after the server starts.
If you do not set the flag while this new sizing is on, vLLM uses 1.0, which means the whole GPU.
The [vLLM 0.34.0 release notes](https://github.com/vllm-project/vllm/releases/tag/v0.34.0) say that in most cases it is best not to set the flag.
If you set a value between 0.8 and 1.0, and that choice holds back 1 GiB or more, vLLM prints a warning when it starts.
One GiB is about one gigabyte of memory.
On vLLM 0.34 or newer, the 0.90 value in these scripts turns off part of the new automatic KV cache sizing, and it prints that warning when the held-back 10 percent is 1 GiB or more.
If the GPU is used only by this server, you can delete the flag to get a bigger cache.
Keep the flag when the GPU is shared with other programs, because those programs need the memory you left free.
Also keep the flag when vLLM serves weights to a TRL training run.
TRL is the Hugging Face library that trains language models.
The [TRL 1.19.0 release notes](https://github.com/huggingface/trl/releases/tag/v1.19.0) say that a vLLM default of 1.0 runs out of memory the first time training copies new weights onto the server, so TRL's own documented server commands pass 0.9, which is the same setting as 0.90.
On vLLM older than 0.34, the 0.90 value is the normal recommendation, so leave the flag as it is written in the scripts.
