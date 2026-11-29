# strata-nvfp4

[English](README.md)

在一台 48GB RTX 4090、64GB 内存的 PC 上运行 NVIDIA 的 Qwen3.8-Flash-Next-NVFP4。

C16 配置直读 NVIDIA 原始模型，并使用 DFlash2 推测解码。服务支持 256K 上下文、图片输入、工具调用，以及 OpenAI Chat Completions、Responses 和 Anthropic Messages 接口。引擎基于 [Strata](https://github.com/Niko1221/Strata)。

## 模型

**NVIDIA Qwen3.8-Flash-Next-NVFP4** 有 48 层，每层 512 个专家，每个 token 选择 10 个。引擎从 9 个原始 ModelOpt safetensors 分片直读全部 24,576 个专家，在内存中排列 NVFP4 编码和缩放因子。稠密权重也从原始分片读取，FP8 PLE 行直接取自 `model-fp8-mtp-ple.safetensors`。DFlash2 使用单独的草稿模型包。

- [Hugging Face：nvidia/Qwen3.8-Flash-Next-NVFP4](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4)
- [ModelScope：nv-community/Qwen3.8-Flash-Next-NVFP4](https://modelscope.cn/models/nv-community/Qwen3.8-Flash-Next-NVFP4)

Hugging Face 按仓库清单记录的提交下载，ModelScope 从镜像的 `master` 分支下载。两种来源以及通过 `--skip-download` 指定的已有模型，都会按同一份清单校验模型文件。[模型文件清单](data/checkpoint-manifest.json)

| C16 实测配置使用的模型与运行数据 | 文件大小 |
|---|---:|
| 完整 NVIDIA 模型，已含 53.72 GB 的 FP8 PLE/MTP 文件 | 132.73 GB |
| DFlash2 Q4_0 草稿模型包 | 339.69 MB |
| 张量索引、分词器、草稿词表、专家排序和 PLE 热点行列表 | 31.19 MB |
| 视觉投影权重与视觉分词器（启用图片输入时） | 918.49 MB |

启用图片输入时，上述文件合计 **134.02 GB（124.82 GiB）**。如果已有完整原始模型，其余三项合计 **1.29 GB**。引擎、编译目录和 Python/CUDA 依赖另占空间。

## 机器

| 部件 | 实测配置 |
|---|---|
| GPU | 单张 RTX 4090，48GB，SM89；驱动报告 49140 MiB |
| CPU | Intel Core i7-13700KF，16 核／24 线程 |
| 内存 | 64GB |
| 磁盘 | SATA SSD，500GB |
| 系统 | Ubuntu 24.04.4 LTS |
| CUDA／驱动 | CUDA Toolkit 13.2／595.104.02 |

这里使用的是 48GB 显存配置。安装脚本和下表均以这台机器为准；标准 24GB RTX 4090 需要另行调整显存预算。

## 吞吐

2026-11-29 在上述 48GB RTX 4090 上使用 C16 实测一组冷请求、两组热请求。冷组是模型就绪后的首组，每组的 A、B 两条请求同时发出。每条请求的前缀缓存命中为零，最多输出 256 token。服务使用 W4A8 prefill、W4A16 decode、DFlash2、32,768 token 的 prefill 分块和 262,144 token 上下文。[实测 C16 源码](https://github.com/yhfgyyf/strata-nvfp4/commit/5b8593fbca8a7e19552c84138a954e91701d319b)

| 请求 | 输入 token | 实际输出 token | Prefill（token/s） | Decode（token/s） | 首 token 延迟（秒） |
|---|---:|---:|---:|---:|---:|
| 冷 A | 28,542 | 256 | 2,771.2 | 110.9 | 10.30 |
| 冷 B | 16,880 | 256 | 3,743.6 | 69.5 | 4.51 |
| 热 1 A | 28,032 | 217 | 2,880.2 | 77.6 | 9.73 |
| 热 1 B | 28,400 | 256 | 2,877.8 | 77.9 | 9.87 |
| 热 2 A | 41,835 | 256 | 2,757.5 | 116.5 | 15.17 |
| 热 2 B | 30,301 | 256 | 4,849.2 | 69.0 | 6.25 |

每行是一条请求。Prefill 用输入 token 数除以请求发出至首个非空流式增量的实际耗时，decode 用其余输出 token 数除以该增量至流关闭的耗时。10 月打包版本的单客户端历史数据见 [PERFORMANCE.md](docs/PERFORMANCE.md)。

## 安装

直读安装需要 Linux x86-64、Python 3.12 或更高版本、C++ 编译器、CUDA Toolkit，以及本地已有的兼容 DFlash2 草稿模型包。两种下载来源都通过 `--raw-dflash2` 指定草稿模型。

```bash
git clone https://github.com/yhfgyyf/strata-nvfp4.git
cd strata-nvfp4
./setup.sh --source modelscope \
  --raw-dflash2 /path/to/qwen3.8-flash-next-dflash2.strata1.q4_0-selq4.pack --start
```

使用 Hugging Face 时改为 `--source huggingface`。如果已有完整模型，可直接指定其目录。

```bash
./setup.sh --skip-download --model-dir /path/to/Qwen3.8-Flash-Next-NVFP4 \
  --raw-dflash2 /path/to/qwen3.8-flash-next-dflash2.strata1.q4_0-selq4.pack --start
```

安装后请保留原始模型目录和草稿模型包。安装器默认将索引和分词器写入 `runtime/modelopt-metadata-direct/`。仅需文本时可加 `--no-vision`。省略 `--raw-dflash2` 会走 MTP 打包安装流程。[安装详解](docs/INSTALL.md#running-from-the-original-nvfp4-checkpoint-with-dflash2)

通过编码助手安装时，可提供两个本地路径，并使用下面的指令。

> 按 docs/AI_SETUP.md 准备环境，用 `--skip-download --model-dir <原始模型目录> --raw-dflash2 <草稿模型包>` 安装 strata-nvfp4，然后启动服务。

## 使用

前台启动，按 `Ctrl+C` 关闭：

```bash
./start.sh
```

后台启动、查看状态和关闭：

```bash
./service.sh start
./service.sh status
./service.sh stop
```

浏览器打开 `http://127.0.0.1:30001`。客户端设置：

| 项目 | 值 |
|---|---|
| Base URL | `http://127.0.0.1:30001/v1` |
| 模型名 | `Qwen3.8-flash-next` |
| 本地 API Key | 未配置鉴权时可填 `local` |
| Chat Completions | `/v1/chat/completions` |
| Responses | `/v1/responses` |

```bash
curl http://127.0.0.1:30001/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen3.8-flash-next","messages":[{"role":"user","content":"用三句话介绍这台本地模型。"}],"max_tokens":256,"reasoning_effort":"none"}'
```

Responses、图片和工具调用示例见 [API.md](docs/API.md)。对外提供服务时，在配置中同时设置监听地址和 `api_key`，参见安装文档。

## 运行配置

下列两种配置均使用 NVFP4 专家权重、W4A16 decode、INT8 KV、两个请求槽和 262,144 token 上下文。推测解码均使用 DFlash2，参数为 `--spec 4`。

| 参数 | `--raw-dflash2` 新安装 | 实测 C16 |
|---|---|---|
| Prefill 计算 | W4A16 | W4A8 |
| Prefill 分块／ring 槽数 | 8,192 / 256 | 32,768 / 256 |
| PLE 读取 | 内存映射 | 直接 I/O |
| 为常驻 PLE 行预留的主机内存 | 0 MiB | 7,936 MiB，锁页 |

安装器默认写入 `strata.json`。可用 `--context`、`--parallel` 和 `--port` 设置上下文上限、请求槽数和监听端口。如用 `--config` 另存配置，运行 `start.sh` 或 `service.sh` 时将 `STRATA_CONFIG` 设为该文件路径。

## 相对 Strata 的改动

- 支持从原始模型直读 ModelOpt NVFP4 专家、稠密张量和 FP8 PLE 行。
- 增加 NVFP4 W4A16 fused MoE、CPU 专家计算及相关加载适配。
- 合入 aux CPU 选择，增加 prefill 内存／搬运记录和可选缓冲紧缩。
- 提前搬运 PLE 原始字节，在 GPU 上展开为 FP32，并启用 CPU 原始行缓存。
- 补充思考循环及长数字串检测、工具调用恢复。
- 提供安装器，校验 NVIDIA 模型文件并生成运行所需的元数据。

源文件和工具入口见 [CHANGES.md](docs/CHANGES.md)。

## 更新记录

### 2026-11-29

- 支持配合 DFlash2 草稿模型直读 ModelOpt 专家、dense 和 PLE 权重。
- 增加双长请求配对 prefill，支持将常驻的 PLE 行锁定在主机内存中。

### 2026-10-14

- 安装器默认设置 `STRATA_EXCHANGE_ROTATE=1`。符合条件的 mapped RAM 交换缓冲区在专家交换时转移所有权，省去 host commit 复制；H2D/D2H 搬运仍保留。

## 许可证

代码保留 Strata 的 MIT License。感谢 [Niko1221/Strata](https://github.com/Niko1221/Strata)、[sergqwer/strata-nvfp4](https://github.com/sergqwer/strata-nvfp4) 和 [llama.cpp／ggml](https://github.com/ggml-org/llama.cpp) 的实现。第三方代码和模型的许可见 [THIRD_PARTY.md](docs/THIRD_PARTY.md)。
