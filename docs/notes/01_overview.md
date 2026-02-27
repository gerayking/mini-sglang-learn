# 第一阶段：宏观理解

## 1. 项目定位与特性

Mini-SGLang 是 [SGLang](https://github.com/sgl-project/sglang) 的轻量级实现，约 5,000 行 Python 代码，定位为：
- **高性能推理引擎**：达到 SOTA 级别的吞吐量和延迟
- **透明参考实现**：代码清晰、模块化、完整类型标注，供研究者和开发者学习

**平台限制**：仅支持 Linux（x86_64/aarch64），依赖 `sgl-kernel`、`flashinfer` 等 Linux 专用 CUDA kernel。Windows 用户需通过 WSL2 或 Docker 使用。

**核心优化技术**：
| 技术 | 作用 |
|------|------|
| Radix Cache | 跨请求复用共享前缀的 KV Cache，避免重复计算 |
| Chunked Prefill | 将长 prompt 分块处理，降低峰值显存，防止 OOM |
| Overlap Scheduling | CPU 调度与 GPU 计算重叠执行，隐藏调度开销 |
| Tensor Parallelism | 跨多 GPU 分片推理，支持大模型 |
| CUDA Graph | 捕获并回放 decode 阶段的计算图，减少 CPU launch 开销 |
| FlashAttention / FlashInfer | 高性能 attention kernel，支持 paged KV cache |

**支持模型**：Llama-3 系列、Qwen-3 系列（含 MoE）、Qwen-2.5 系列

## 2. 系统架构

### 2.1 多进程架构

系统由 4 类独立进程组成，通过 ZMQ（控制消息）和 NCCL（GPU 张量同步）通信：

```
┌──────────┐   ZMQ    ┌───────────┐   ZMQ    ┌─────────────────┐   ZMQ    ┌──────────────┐
│API Server│ ←──────→ │ Tokenizer │ ───────→ │ Scheduler Rank0 │ ───────→ │ Detokenizer  │
│ (FastAPI) │          │  Worker   │          │   (Engine 0)    │          │   Worker     │
└──────────┘          └───────────┘          └────────┬────────┘          └──────────────┘
                                                      │ NCCL
                                               ┌──────┴───────┐
                                               │Scheduler Rank1│
                                               │  (Engine 1)   │
                                               └───────────────┘
                                                     ...
```

- **API Server**：用户入口，提供 OpenAI 兼容 API（`/v1/chat/completions`）
- **Tokenizer Worker**：文本 → token_ids，可配置多个（`--num-tokenizer`），也可与 Detokenizer 共享进程（默认）
- **Detokenizer Worker**：token_ids → 文本
- **Scheduler Worker**：每 GPU 一个，核心调度与推理执行进程，内含 `Engine` 实例

### 2.2 数据流

一个请求的完整生命周期：

1. **User** → `API Server`：发送 HTTP 请求
2. `API Server` → `Tokenizer`：通过 ZMQ 转发原始文本
3. `Tokenizer` → `Scheduler(Rank 0)`：tokenize 后发送 `UserMsg`（含 input_ids + SamplingParams）
4. `Scheduler(Rank 0)` → 所有 Scheduler：通过 NCCL 广播请求
5. 所有 Scheduler 各自调度，调用本地 `Engine.forward_batch()` 执行推理
6. `Scheduler(Rank 0)` → `Detokenizer`：将输出 token 发送到 detokenizer
7. `Detokenizer` → `API Server`：解码为文本，通过 ZMQ 返回 `UserReply`
8. `API Server` → **User**：流式返回结果

### 2.3 模块职责一览

| 模块 | 职责 |
|------|------|
| `minisgl.server` | CLI 参数解析、多进程启动、FastAPI HTTP 服务 |
| `minisgl.core` | 核心数据结构：`Req`、`Batch`、`Context`、`SamplingParams` |
| `minisgl.message` | ZMQ 消息定义与序列化（前端 `UserReply` / 后端 `UserMsg`） |
| `minisgl.tokenizer` | tokenize/detokenize worker 实现 |
| `minisgl.scheduler` | 调度器：管理 prefill/decode 队列、cache 分配、驱动 Engine |
| `minisgl.engine` | 推理引擎：模型加载、KV cache、page table、CUDA graph、采样 |
| `minisgl.models` | 模型实现（Llama、Qwen3/MoE）、权重加载与 TP 分片 |
| `minisgl.layers` | TP 支持的基础层（linear、norm、embedding、RoPE、attention、MoE） |
| `minisgl.attention` | Attention 后端（FlashAttention、FlashInfer、TRT-LLM） |
| `minisgl.kvcache` | KV Cache 池（MHA）+ 前缀缓存（Radix / Naive） |
| `minisgl.distributed` | 分布式通信（torch.distributed / PyNCCL） |
| `minisgl.kernel` | 自定义 CUDA kernel（tvm-ffi 绑定 + JIT 编译） |
| `minisgl.llm` | 离线批量推理 Python 接口 |
| `minisgl.utils` | 日志、ZMQ 封装、torch 工具等 |

## 3. 特性与配置项

| 特性 | 默认状态 | 配置方式 | 说明 |
|------|:--------:|----------|------|
| Online Serving | 启用 | `--host`、`--port` | OpenAI 兼容 API，默认端口 1919 |
| Interactive Shell | 关闭 | `--shell` | 终端交互模式，`/reset` 清除历史 |
| Tensor Parallelism | 1 GPU | `--tp n` | 多 GPU 张量并行 |
| Chunked Prefill | 启用 | `--max-prefill-length n` | 长 prompt 分块，默认自动，不建议设太小 |
| Page Size | 自动 | `--page-size n` | KV Cache 的页面大小 |
| Attention Backend | 自动 | `--attn fa,fi` | 支持 `fa`/`fi`/`trtllm`，可分别指定 prefill/decode |
| CUDA Graph | 启用 | `--cuda-graph-max-bs n` | 设为 0 禁用 |
| Radix Cache | 启用 | `--cache naive` | 切换为朴素策略（无 prefix 复用） |
| Overlap Scheduling | 启用 | 环境变量 `MINISGL_DISABLE_OVERLAP_SCHEDULING=1` | 重叠 CPU 调度与 GPU 计算 |
| MoE Backend | auto | `--moe-backend` | MoE 专家计算后端 |

## 4. 依赖关系

**构建系统**：setuptools >= 61.0 + wheel，包目录 `python/`

**核心运行时依赖**：
| 依赖 | 作用 |
|------|------|
| `torch < 2.10.0` | PyTorch 基础框架 |
| `transformers >= 4.56.0` | HuggingFace 模型加载与 tokenizer |
| `flashinfer-python >= 0.5.3` | FlashInfer attention kernel + sampling API |
| `sgl_kernel >= 0.3.17.post1` | SGLang 自定义 CUDA kernel（FlashAttention 等） |
| `apache-tvm-ffi >= 0.1.4` | TVM FFI，用于 CUDA kernel 的 Python 绑定和 JIT |
| `quack-kernels` | 额外 CUDA kernel |
| `pyzmq` | ZeroMQ 进程间通信 |
| `fastapi` + `uvicorn` | HTTP API 服务器 |
| `accelerate` | 模型加载辅助 |
| `msgpack` | 消息序列化 |
| `modelscope` | ModelScope 模型下载（可选源） |
| `prompt_toolkit` | 交互式 shell |
| `openai` | OpenAI 客户端（用于测试/benchmark） |

## 5. 启动流程

### 5.1 入口点 `__main__.py`

```python
# python/minisgl/__main__.py (5行)
from .server import launch_server
assert __name__ == "__main__"
launch_server()
```

`python -m minisgl` 直接调用 `launch_server()`。

### 5.2 `launch.py` 启动过程

`launch_server(run_shell=False)` 执行以下流程：

```
1. parse_args()  →  解析 CLI 参数，生成 ServerArgs
2. start_subprocess()  →  启动子进程
   ├── N 个 Scheduler 进程 (N = tp_size, 每个对应一个 GPU)
   │   └── 每个进程: Scheduler(args) → sync_all_ranks() → run_forever()
   ├── 1 个 Detokenizer 进程 (tokenize_worker)
   └── num_tokenizer 个 Tokenizer 进程 (默认 0，与 detokenizer 共享)
3. 等待所有子进程就绪 (ack_queue 收到 num_tokenizers + 2 条确认)
4. run_api_server()  →  在主进程启动 FastAPI 服务器
```

**关键细节**：
- 使用 `mp.set_start_method("spawn")` 确保 CUDA context 隔离
- 每个 Scheduler 进程通过 `DistributedInfo(rank, world_size)` 标识自身
- 只有 primary rank (rank 0) 发送 ack 确认
- Scheduler 运行在 `torch.inference_mode()` 下
- Shell 模式会强制 `cuda_graph_max_bs=1`、`max_running_req=1`、`silent_output=True`

### 5.3 `ServerArgs` 关键配置项

`ServerArgs` 继承链：`ServerArgs` → `SchedulerConfig` → `EngineConfig`

```
ServerArgs (server/)
├── server_host: str = "127.0.0.1"
├── server_port: int = 1919
├── num_tokenizer: int = 0          # 0 表示与 detokenizer 共享
├── silent_output: bool = False
├── zmq_*_addr                      # IPC 地址（自动生成）
│
├── SchedulerConfig (scheduler/)
│   ├── max_extend_tokens: int       # chunked prefill 预算
│   ├── cache_type: str              # "radix" | "naive"
│   ├── offline: bool
│   ├── zmq_backend_addr / zmq_detokenizer_addr  # IPC 地址
│   │
│   └── EngineConfig (engine/)
│       ├── model_path: str          # 模型路径或 HF repo ID
│       ├── tp_info: DistributedInfo # TP rank/size 信息
│       ├── dtype: torch.dtype       # 数据类型
│       ├── attention_backend        # attention 后端
│       ├── page_size: int           # 页面大小
│       ├── memory_ratio: float      # GPU 显存比例
│       ├── cuda_graph_max_bs: int   # CUDA graph 最大 batch size
│       ├── max_running_req: int     # 最大并发请求数
│       ├── use_dummy_weight: bool   # 测试用
│       └── use_pynccl: bool         # 是否使用 PyNCCL
```

`parse_args()` 的额外处理逻辑：
- `--model-source modelscope`：自动下载模型到本地
- `--dtype auto`：从 HF config 自动推断 dtype
- 自动构建 `DistributedInfo` 并删除 `tensor_parallel_size` 中间变量

## 6. 核心数据结构

### 6.1 `SamplingParams`

```python
@dataclass
class SamplingParams:
    temperature: float = 0.0    # 采样温度，0 = greedy
    top_k: int = -1             # top-k，-1 = 不限制
    top_p: float = 1.0          # top-p (nucleus sampling)
    ignore_eos: bool = False    # 是否忽略 EOS token
    max_tokens: int = 1024      # 最大生成 token 数
```

`is_greedy` 属性：当 `temperature <= 0` 或 `top_k == 1`（且 `top_p == 1.0`）时为贪心采样。

### 6.2 `Req`

表示单个推理请求的完整状态：

```python
@dataclass(eq=False)
class Req:
    input_ids: torch.Tensor       # CPU tensor，包含所有 token（prompt + 已生成）
    table_idx: int                # 在 page_table 中的行索引
    cached_len: int               # 已在 KV cache 中的 token 数（prefix cache 命中部分）
    output_len: int               # 最大输出 token 数
    uid: int                      # 请求唯一标识
    sampling_params: SamplingParams
    cache_handle: BaseCacheHandle # KV cache 句柄（用于引用计数/释放）
```

**派生属性**：
- `device_len`：当前总 token 数（prompt + 已生成）
- `max_device_len`：最大总 token 数（device_len + output_len）
- `extend_len = device_len - cached_len`：本次需要计算的 token 数
- `remain_len = max_device_len - device_len`：剩余可生成的 token 数
- `can_decode`：`remain_len > 0`

**生命周期方法**：
- `complete_one()`：一次 decode 完成后，`cached_len = device_len`，`device_len += 1`
- `append_host(next_token)`：将新 token 追加到 `input_ids`

### 6.3 `Batch`

表示一个推理批次：

```python
@dataclass
class Batch:
    reqs: List[Req]                    # 本批次的请求列表
    phase: Literal["prefill", "decode"] # 阶段标识
    # 由 scheduler 设置:
    input_ids: torch.Tensor            # 拼接后的 input token ids
    positions: torch.Tensor            # 每个 token 的位置编码索引
    out_loc: torch.Tensor              # 输出 KV 写入位置
    padded_reqs: List[Req]             # padding 后的请求列表（CUDA graph 需要固定大小）
    # 由 attention backend 设置:
    attn_metadata: BaseAttnMetadata    # attention 计算所需的元数据
```

### 6.4 `Context`

全局上下文，持有推理所需的全部共享资源：

```python
@dataclass
class Context:
    page_size: int
    page_table: torch.Tensor           # page table（page_size=1 视角）
    attn_backend: BaseAttnBackend      # attention 计算后端
    moe_backend: BaseMoeBackend        # MoE 计算后端
    kv_cache: BaseKVCachePool          # KV Cache 存储池
    _batch: Batch | None               # 当前活跃批次
```

- 通过 `forward_batch(batch)` 上下文管理器设置/清除当前批次
- 通过 `set_global_ctx()` / `get_global_ctx()` 全局单例访问
- 各 layer（attention、linear 等）通过 `get_global_ctx()` 获取共享资源
