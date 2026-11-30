# strata-nvfp4

[简体中文](README.zh-CN.md)

NVIDIA Qwen3.8-Flash-Next-NVFP4 on one RTX 4090 with 48GB VRAM and 64GB system RAM.

The C17 configuration loads the original NVIDIA checkpoint directly and uses DFlash2 for speculative decoding. The server supports a 256K context, image input, tool calls, OpenAI Chat Completions and Responses, and Anthropic Messages. It is based on [Strata](https://github.com/Niko1221/Strata).

## Model

**NVIDIA Qwen3.8-Flash-Next-NVFP4** has 48 layers, 512 experts per layer and 10 active experts per token. The direct loader reads all 24,576 experts from nine original ModelOpt safetensors shards and arranges their NVFP4 codes and scales in memory. It also reads the dense weights from the checkpoint and the FP8 PLE rows from `model-fp8-mtp-ple.safetensors`. DFlash2 uses a separate draft pack.

- [Hugging Face: nvidia/Qwen3.8-Flash-Next-NVFP4](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4)
- [ModelScope: nv-community/Qwen3.8-Flash-Next-NVFP4](https://modelscope.cn/models/nv-community/Qwen3.8-Flash-Next-NVFP4)
- [DFlash2 draft pack (Strata v0.2.16 release, Apache-2.0)](https://github.com/Niko1221/Strata/releases/download/v0.2.16/qwen3.8-flash-next-dflash2.strata1.q4_0-selq4.pack) — `qwen3.8-flash-next-dflash2.strata1.q4_0-selq4.pack` (`339.69 MB`, SHA-256 `4df2e5ab2b47c064afbe662e16e4f06569877125c2d0e2123a4ac755266c664c`), Strata-tuned and packed from [incoai/Qwen3.8-Flash-Next-DFlash2](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2) ([ModelScope](https://modelscope.cn/models/incoai/Qwen3.8-Flash-Next-DFlash2) carries the upstream safetensors weights, not the `.pack` file)

Hugging Face downloads use the revision in the repository manifest. ModelScope downloads use the mirror's `master` branch. Setup verifies the model files against the same manifest for both sources and for existing checkpoints supplied with `--skip-download`. [Checkpoint manifest](data/checkpoint-manifest.json)

| Model and runtime data in the measured C17 installation | File size |
|---|---:|
| Complete NVIDIA checkpoint, including the 53.72 GB FP8 PLE/MTP file | 132.73 GB |
| DFlash2 Q4_0 draft pack | 339.69 MB |
| Tensor indexes, tokenizer, draft vocabulary, expert ranking and PLE row profile | 31.19 MB |
| Image projector and vision tokenizer (with image input enabled) | 918.49 MB |

Together these files occupy **134.02 GB (124.82 GiB)** with image input enabled. If you already have the checkpoint, the other three rows total **1.29 GB**. The engine, build directory and Python/CUDA dependencies take additional space.

## Machine

| Component | Tested configuration |
|---|---|
| GPU | One RTX 4090, 48GB, SM89; driver reports 49,140MiB |
| CPU | Intel Core i7-13700KF, 16 cores / 24 threads |
| RAM | 64GB |
| Storage | 500GB SATA SSD |
| OS | Ubuntu 24.04.4 LTS |
| CUDA / driver | CUDA Toolkit 13.2 / 595.104.02 |

This machine has a 48GB VRAM configuration. The installer defaults and measurements below target this configuration; a standard 24GB RTX 4090 needs a different memory budget.

## Throughput

### Paired 2-concurrency benchmark

On November 29, 2026, the C17 build on the 48GB RTX 4090 processed one cold pair and four warm pairs from real >16K-token logs. The cold pair was the first after the model was ready. A and B started together in each pair, with zero cached input tokens and a 256-token output cap per request. The server used W4A8 FP8 prefill, W4A16 + in-place Q8_0 K32 Tensor Core decode, DFlash2, a 32,768-token prefill chunk and a 262,144-token context. [Measured C17 source](https://github.com/yhfgyyf/strata-nvfp4/commit/d724400)

| Request | Input tokens | Output tokens | Prefill (tokens/s) | Decode (tokens/s) | Time to first token (s) |
|---|---:|---:|---:|---:|---:|
| Cold A | 28,542 | 256 | 2,988.9 | 130.0 | 9.55 |
| Cold B | 16,880 | 256 | 4,070.5 | 74.0 | 4.15 |
| Warm 1 A | 28,032 | 222 | 3,205.8 | 87.5 | 8.74 |
| Warm 1 B | 28,400 | 256 | 3,206.1 | 94.2 | 8.86 |
| Warm 2 A | 21,556 | 256 | 3,044.1 | 111.2 | 7.08 |
| Warm 2 B | 22,063 | 256 | 3,068.6 | 93.4 | 7.19 |
| Warm 3 A | 41,835 | 256 | 3,188.5 | 125.7 | 13.12 |
| Warm 3 B | 30,301 | 256 | 5,212.0 | 81.7 | 5.81 |
| Warm 4 A | 40,302 | 216 | 3,594.3 | 84.1 | 11.21 |
| Warm 4 B | 32,084 | 256 | 2,889.7 | 102.0 | 11.10 |

Each row is one request. Prefill divides input tokens by wall time to the first nonempty streamed delta. Decode divides the remaining output tokens by wall time from that delta to stream close.

### Single-client live workload

On November 30, 2026, engine logs from the same C17 service on single-client multi-turn coding and agent sessions (84.8%–97.5% decode expert VRAM hit rate, 69%–93% DFlash2 acceptance) recorded:

| Workload (single-client engine log) | Context tokens | Cached | Output tokens | Prefill (tokens/s) | Decode (tokens/s) |
|---|---:|---:|---:|---:|---:|
| Uncached 127K prompt | 126,933 | 0 | 907 | 7,234.6 | 119.9 |
| Uncached 117K prompt | 117,369 | 0 | 661 | 6,710.1 | 148.4 |
| Uncached 124K prompt | 124,060 | 0 | 1,399 | 6,532.1 | 127.8 |
| Cached 126K follow-up | 126,447 | 125,452 | 1,344 | 705.7 | 154.6 |
| Cached 12K long generation (93.3% draft acc.) | 11,759 | 10,799 | 1,390 | 869.0 | 182.9 |

Across 20 full-length live responses, single-client decode median was ~141 tokens/s, with instantaneous streaming bursts above 200 tokens/s on high-acceptance spans. The October single-client measurements for the packed runtime are archived in [PERFORMANCE.md](docs/PERFORMANCE.md).

## Install

Direct loading requires Linux x86-64, Python 3.12+, a C++ compiler, CUDA Toolkit and a compatible local DFlash2 draft pack. Specify the pack with `--raw-dflash2` when installing from either model source.

```bash
git clone https://github.com/yhfgyyf/strata-nvfp4.git
cd strata-nvfp4
./setup.sh --source modelscope \
  --raw-dflash2 /path/to/qwen3.8-flash-next-dflash2.strata1.q4_0-selq4.pack --start
```

Use `--source huggingface` for Hugging Face. If you already have the complete checkpoint, point setup at its directory.

```bash
./setup.sh --skip-download --model-dir /path/to/Qwen3.8-Flash-Next-NVFP4 \
  --raw-dflash2 /path/to/qwen3.8-flash-next-dflash2.strata1.q4_0-selq4.pack --start
```

Keep both the original checkpoint and the draft pack available after installation. Setup writes indexes and tokenizer metadata under `runtime/modelopt-metadata-direct/` by default. Use `--no-vision` for a text-only installation. Omitting `--raw-dflash2` selects the packed MTP path. [Installation details](docs/INSTALL.md#running-from-the-original-nvfp4-checkpoint-with-dflash2)

For installation through a coding assistant, provide the two local paths with this instruction.

> Follow docs/AI_SETUP.md. Install strata-nvfp4 using `--skip-download --model-dir <checkpoint-directory> --raw-dflash2 <draft-pack>`, then start the service.

## Run

Start in the foreground; stop with `Ctrl+C`:

```bash
./start.sh
```

Start, inspect and stop a background service:

```bash
./service.sh start
./service.sh status
./service.sh stop
```

The web interface is at `http://127.0.0.1:30001`.

| Client setting | Value |
|---|---|
| Base URL | `http://127.0.0.1:30001/v1` |
| Model name | `Qwen3.8-flash-next` |
| Local API key | `local` when authentication is not configured |
| Chat Completions | `/v1/chat/completions` |
| Responses | `/v1/responses` |

```bash
curl http://127.0.0.1:30001/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen3.8-flash-next","messages":[{"role":"user","content":"Explain Python generators in three sentences."}],"max_tokens":256,"reasoning_effort":"none"}'
```

See [API.md](docs/API.md) for Responses, image and tool-call examples. For access from other machines, configure both the listen address and an `api_key` as described in the installation guide.

## Configuration

Both configurations below use NVFP4 expert weights, W4A16 decode, INT8 KV, two request slots, a 262,144-token context and DFlash2 with `--spec 4`.

| Setting | Fresh `--raw-dflash2` install | Measured C17 |
|---|---|---|
| Prefill computation | W4A16 | W4A8 (SM89 FP8 TC + BF16 Dm, TF32 GDN TC) |
| Dense decode computation | Q8_0 MMVQ | In-place Q8_0 K32 INT8 TC + BF16 `gr_v5_tc` |
| Prefill chunk / ring slots | 8,192 / 256 | 32,768 / 256 |
| PLE reads | Memory-mapped | Direct I/O (4 readers, uring depth 32) |
| Host RAM reserved for resident PLE rows | 0 MiB | 7,936 MiB, locked + 10.5M LRU row cache |

Setup writes `strata.json` by default. Use `--context`, `--parallel` and `--port` to set the context limit, request slots and listen port. Use `--config` for a separate configuration file and set `STRATA_CONFIG` to its path when running `start.sh` or `service.sh`.

## Changes from Strata

- Read ModelOpt NVFP4 experts, dense tensors and FP8 PLE rows from the original checkpoint.
- Add NVFP4 W4A16 fused MoE, CPU expert computation and loader support.
- Include auxiliary CPU selection, prefill memory/transfer accounting and optional buffer compaction.
- Upload PLE rows early as raw bytes, expand them to FP32 on the GPU, and cache raw rows on the CPU.
- Enable reasoning-loop, long-digit-loop and tool-call recovery.
- Provide an installer that verifies the NVIDIA checkpoint and generates its runtime metadata.

See [CHANGES.md](docs/CHANGES.md) for the source and script entry points.

## Changelog

### 2026-11-30

- Optimize SM89 prefill kernels: FP8 E4M3->FP32 NVFP4 MMQ with PRMT LUT and BF16 `Dm` output, FP8 `gr_upmix` Tensor Core, TF32 GDN chunk scan Tensor Core, fused `hc_inject` + absmax, single-tile FP8 activation reuse, and TwoParts QSA prompt attention.
- Optimize decode kernels and scheduling: zero-extra-VRAM in-place Q8_0 K32 INT8 Tensor Core (`T=1..16`), zero-spill `Q8Group` + BF16 `gr_v5_tc`, async Maya, async double-buffered paired route refill, balanced multi-chunk continuation, and dynamic verify buffer sizing for vision + long-KV coexistence.

### 2026-11-29

- Add direct loading of ModelOpt expert, dense and PLE weights with a DFlash2 draft pack.
- Add paired prefill for two long requests and optional host-memory locking for resident PLE rows.

### 2026-10-14

- Enable `STRATA_EXCHANGE_ROTATE=1` in the installer defaults. Eligible mapped RAM exchange buffers change ownership during expert swaps, avoiding the host commit copy; H2D/D2H transfers remain.

## License

The code retains Strata's MIT License. Model weights follow the licenses on the NVIDIA model page. Based on work from [Niko1221/Strata](https://github.com/Niko1221/Strata), [sergqwer/strata-nvfp4](https://github.com/sergqwer/strata-nvfp4) and [llama.cpp/ggml](https://github.com/ggml-org/llama.cpp). See [THIRD_PARTY.md](docs/THIRD_PARTY.md).
