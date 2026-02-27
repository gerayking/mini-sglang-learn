# Mini-SGLang 项目阅读大纲（3 小时计划）

## 项目概览

Mini-SGLang 是 SGLang 的轻量级实现，用约 **5,000 行 Python + CUDA C++** 构建了一个高性能 LLM 推理服务框架。支持 Llama-3、Qwen-2.5/3（含 MoE）等模型，集成了 Radix Cache、Chunked Prefill、Overlap Scheduling、Tensor Parallelism、CUDA Graph 等多项关键优化。

**架构总览**：多进程架构，通过 ZMQ 进程间通信 + NCCL 跨 GPU 同步

```
User → API Server → Tokenizer → Scheduler(Rank 0) → 所有 Scheduler → Engine → Detokenizer → User
```

---

## 第一阶段：宏观理解（40 分钟）

> 目标：理解项目定位、整体架构、启动流程

| 顺序 | 文件 | 行数 | 阅读时间 | 重点 |
|:---:|------|:---:|:---:|------|
| 1 | `README.md` | 187 | 5 min | 项目特性、支持模型、Quick Start |
| 2 | `docs/structures.md` | 50 | 5 min | **系统架构图**、模块职责一览（最重要的地图） |
| 3 | `docs/features.md` | 60 | 5 min | 所有特性开关和配置方式 |
| 4 | `pyproject.toml` | 141 | 3 min | 依赖关系、构建配置 |
| 5 | `python/minisgl/__main__.py` | 5 | 1 min | 入口点 → `launch_server()` |
| 6 | `python/minisgl/server/launch.py` | 118 | 8 min | **启动流程**：解析参数 → 启动 TP scheduler 进程 → tokenizer/detokenizer 进程 → API server |
| 7 | `python/minisgl/server/args.py` | 269 | 8 min | `ServerArgs` 所有配置项，理解系统可调参数 |
| 8 | `python/minisgl/core.py` | 137 | 5 min | **核心数据结构**：`Req`、`Batch`、`Context`、`SamplingParams` |

---

## 第二阶段：请求处理链路（50 分钟）

> 目标：沿请求的完整生命周期，理解从 HTTP 到 token 生成的全链路

| 顺序 | 文件 | 行数 | 阅读时间 | 重点 |
|:---:|------|:---:|:---:|------|
| 9 | `python/minisgl/server/api_server.py` | 445 | 12 min | FastAPI 路由、`FrontendManager`（ZMQ 收发）、流式响应、shell 模式 |
| 10 | `python/minisgl/message/frontend.py` | 30 | 2 min | 前端消息：`UserReply`、`BatchFrontendMsg` |
| 11 | `python/minisgl/message/backend.py` | 42 | 3 min | 后端消息：`UserMsg`、`AbortBackendMsg`、`ExitMsg` |
| 12 | `python/minisgl/tokenizer/` (tokenize.py + detokenize.py + server.py) | ~120 | 5 min | tokenizer/detokenizer worker 的 ZMQ 通信循环 |
| 13 | `python/minisgl/scheduler/io.py` | 134 | 5 min | Scheduler I/O Mixin：消息收发、多 rank 同步 |
| 14 | `python/minisgl/scheduler/scheduler.py` | 270 | 15 min | **核心调度循环**：overlap scheduling、prefill/decode 调度策略、batch 准备、前向推理、结果处理 |
| 15 | `python/minisgl/scheduler/config.py` | 42 | 3 min | `SchedulerConfig`：chunk prefill 预算、cache 类型 |
| 16 | `python/minisgl/llm/llm.py` | 99 | 5 min | 离线批量推理接口 `LLM.generate()` |

---

## 第三阶段：调度与缓存（35 分钟）

> 目标：理解 prefill/decode 调度逻辑、KV Cache 管理和 Radix Tree

| 顺序 | 文件 | 行数 | 阅读时间 | 重点 |
|:---:|------|:---:|:---:|------|
| 17 | `python/minisgl/scheduler/prefill.py` | 163 | 8 min | `PrefillManager`/`PrefillAdder`：资源分配、**chunked prefill 分块逻辑** |
| 18 | `python/minisgl/scheduler/decode.py` | 40 | 3 min | `DecodeManager`：decode batch 调度 |
| 19 | `python/minisgl/scheduler/cache.py` | 147 | 8 min | `CacheManager`：page 分配/释放、**prefix cache 匹配/插入/驱逐** |
| 20 | `python/minisgl/scheduler/table.py` | 22 | 2 min | `TableManager`：page table 行索引管理 |
| 21 | `python/minisgl/kvcache/base.py` | 136 | 5 min | KV Cache 抽象接口、`SizeInfo`、`MatchResult` |
| 22 | `python/minisgl/kvcache/radix_cache.py` | 237 | 7 min | **Radix Tree 实现**：LRU 驱逐、引用计数、节点分裂与合并 |
| 23 | `python/minisgl/kvcache/naive_cache.py` | 46 | 2 min | 无缓存基线对比 |

---

## 第四阶段：推理引擎（30 分钟）

> 目标：理解模型推理执行、CUDA Graph、采样策略

| 顺序 | 文件 | 行数 | 阅读时间 | 重点 |
|:---:|------|:---:|:---:|------|
| 24 | `python/minisgl/engine/config.py` | 56 | 3 min | `EngineConfig`：模型/TP/dtype/attention 配置 |
| 25 | `python/minisgl/engine/engine.py` | 236 | 12 min | **Engine 核心**：模型加载、KV cache 分配、page table 初始化、`forward_batch` 执行推理 |
| 26 | `python/minisgl/engine/graph.py` | 172 | 10 min | **CUDA Graph**：`GraphRunner` 捕获/replay 机制 |
| 27 | `python/minisgl/engine/sample.py` | 76 | 5 min | `Sampler`：greedy/top-k/top-p 采样 |

---

## 第五阶段：模型与计算层（30 分钟）

> 目标：理解模型结构、Attention 后端、TP 并行层

| 顺序 | 文件 | 行数 | 阅读时间 | 重点 |
|:---:|------|:---:|:---:|------|
| 28 | `python/minisgl/models/config.py` | 79 | 3 min | `ModelConfig`/`RotaryConfig` |
| 29 | `python/minisgl/models/llama.py` | 86 | 5 min | Llama 模型：Decoder Layer + CausalLM 结构 |
| 30 | `python/minisgl/models/qwen3.py` | 84 | 3 min | Qwen3：与 Llama 差异（QK Norm） |
| 31 | `python/minisgl/models/qwen3_moe.py` | 84 | 3 min | Qwen3 MoE：MLP → MoE 替换 |
| 32 | `python/minisgl/models/weight.py` | 88 | 5 min | **权重加载与 TP 分片逻辑** |
| 33 | `python/minisgl/layers/attention.py` | 58 | 3 min | Attention 层：QKV 分割、RoPE、调用 backend |
| 34 | `python/minisgl/layers/linear.py` | 128 | 5 min | **TP 并行线性层**：ColParallel、RowParallel、QKV Merged |
| 35 | `python/minisgl/layers/moe.py` | 60 | 3 min | MoE 层：路由 + 专家计算 |

---

## 第六阶段：底层实现（25 分钟）

> 目标：理解 Attention 后端、KV 存储、分布式通信

| 顺序 | 文件 | 行数 | 阅读时间 | 重点 |
|:---:|------|:---:|:---:|------|
| 36 | `python/minisgl/attention/base.py` | 64 | 3 min | Attention 后端抽象接口 |
| 37 | `python/minisgl/attention/fa.py` | 183 | 7 min | **Flash Attention 后端**：paged KV cache + CUDA graph |
| 38 | `python/minisgl/attention/fi.py` | 267 | 8 min | **FlashInfer 后端**：prefill/decode wrapper |
| 39 | `python/minisgl/kvcache/mha_pool.py` | 69 | 3 min | MHA KV Cache 池：内存布局与存取 |
| 40 | `python/minisgl/distributed/impl.py` | 98 | 4 min | all_reduce/all_gather 双实现（torch.distributed + PyNCCL） |

---

## 第七阶段：辅助模块 + 测试（10 分钟）

> 目标：快速浏览工具类、环境配置、测试覆盖

| 顺序 | 文件 | 行数 | 阅读时间 | 重点 |
|:---:|------|:---:|:---:|------|
| 41 | `python/minisgl/env.py` | 89 | 2 min | 环境变量管理 |
| 42 | `python/minisgl/utils/` 目录 | ~200 | 3 min | logger、ZMQ 封装、torch 工具等（浏览即可） |
| 43 | `python/minisgl/kernel/` 目录 | ~400 | 3 min | CUDA kernel 绑定（JIT 编译、NCCL、Radix C++）（浏览了解结构） |
| 44 | `tests/` 目录 | 7 文件 | 2 min | 测试覆盖范围：scheduler、cache 分配、kernel、序列化 |

---

## 时间汇总

| 阶段 | 内容 | 时间 |
|:---:|------|:---:|
| 一 | 宏观理解（架构、启动、数据结构） | 40 min |
| 二 | 请求处理链路（API → Scheduler） | 50 min |
| 三 | 调度与缓存（Prefill/Decode、Radix Cache） | 35 min |
| 四 | 推理引擎（Engine、CUDA Graph、采样） | 30 min |
| 五 | 模型与计算层（Llama/Qwen、TP 并行层） | 30 min |
| 六 | 底层实现（Attention 后端、KV 存储、分布式） | 25 min |
| 七 | 辅助模块 + 测试（快速浏览） | 10 min |
| **总计** | | **220 min ≈ 3h 40min** |

> 如果时间紧张，**第七阶段可跳过**（节省 10 min），**第六阶段的 FlashInfer 后端可只看接口不看细节**（再省 5 min），即可压缩到 **3 小时以内**。

---

## 核心阅读建议

1. **先抓主线**：`launch.py` → `scheduler.py` → `engine.py` 是整个系统的骨架
2. **数据结构优先**：`core.py` 定义的 `Req`/`Batch`/`Context` 贯穿全系统，务必先理解
3. **关注 Radix Cache**：`radix_cache.py` 是本项目的核心优化亮点（237 行）
4. **对比阅读**：`fa.py` vs `fi.py` 可对比两种 Attention 后端实现差异；`radix_cache.py` vs `naive_cache.py` 对比有无 prefix cache 的差异

---

## 模块代码量统计

| 类别 | 文件数 | 总行数 |
|------|:------:|:------:|
| 核心模块 | 4 | 235 |
| 服务器模块 | 3 | 832 |
| 引擎模块 | 4 | 540 |
| 调度器模块 | 7 | 818 |
| 模型模块 | 6 | 436 |
| Attention 模块 | 3 | 514 |
| KV Cache 模块 | 4 | 488 |
| Layers 模块 | 3 | 246 |
| 分布式模块 | 2 | 137 |
| 消息模块 | 2 | 72 |
| LLM 离线推理 | 1 | 99 |
| **总计** | **39** | **4,417** |
