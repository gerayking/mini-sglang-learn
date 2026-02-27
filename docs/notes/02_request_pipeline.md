# 第二阶段：请求处理链路

## 1. Tokenizer / Detokenizer Worker

> 源码：`tokenizer/server.py`（主循环）、`tokenizer/tokenize.py`、`tokenizer/detokenize.py`

tokenizer server 是一个**双向中转进程**，同时承担 tokenize 和 detokenize 职责，通过 ZMQ 与 API Server 和 Scheduler 通信。

接收的消息类型：
- `TokenizeMsg`：来自 API Server（用户请求方向）
- `DetokenizeMsg`：来自 Scheduler（生成结果方向）
- `AbortMsg`：来自 API Server（用户取消）

### 1.1 tokenize 流程

**方向**：API Server → Tokenizer → Scheduler

1. 收到 `TokenizeMsg(uid, text, sampling_params)`
2. `TokenizeManager.tokenize()` 处理：
   - 若 `text` 是 list（messages 格式）→ `tokenizer.apply_chat_template()` 转为完整 prompt 字符串
   - 若 `text` 是 str（纯文本）→ 直接使用
   - 调用 `tokenizer.encode(prompt)` → 得到 `int32` 的 1D tensor
3. 构造 `UserMsg(uid, input_ids, sampling_params)` 发往 Scheduler（`zmq_backend_addr`）

### 1.2 detokenize 流程

**方向**：Scheduler → Tokenizer → API Server

这是**流式增量解码**——Scheduler 每 decode 一步产出 1 个 token，立即发送 `DetokenizeMsg(uid, next_token, finished)`。

`DetokenizeManager` 内部维护了每个请求的 `DecodeStatus`：

```
DecodeStatus:
    decoded_ids: List[int]   # 累积所有已收到的 token ids
    decoded_str: str         # 已确认可输出的完整字符串
    read_offset: int         # 已读取的 token 位置
    surr_offset: int         # surrogate 起始位置（处理不完整字符）
    sent_offset: int         # 已发送给用户的字符串长度
```

处理步骤：
1. 收到 `DetokenizeMsg(uid, next_token, finished)`
2. 将 `next_token` 追加到 `decoded_ids`（EOS 且 finished 时跳过）
3. 准备两个 id 切片并批量解码：
   - `read_ids = decoded_ids[surr_offset:]` → `read_str`（包含新 token 的片段）
   - `surr_ids = decoded_ids[surr_offset:read_offset]` → `surr_str`（不含新 token 的老片段）
4. 提取增量文本：`new_text = read_str[len(surr_str):]`（新解码结果减去老解码结果）
5. 根据 Unicode 完整性分两种情况：
   - **正常情况**（`new_text` 非空且不以 `�` 结尾）：Unicode 字符完整，更新 `decoded_str`，推进 `surr_offset` 和 `read_offset`
   - **不完整字符**（`new_text` 以 `�` 结尾或为空）：当前 token 还不能组成完整字符（如多字节 UTF-8 拆成多个 token），调用 `find_printable_text()` 尽量提取可打印部分，**不推进 offset**——下一轮继续拼接

   示例（中文字符 `"你"` 被拆成 token A、B 两个 token）：
   ```
   第 1 轮：收到 token A
     decoded_ids = [A]
     read_ids = [A] → decode → "�"     （不完整）
     surr_ids = []  → decode → ""
     new_text = "�" → 以 � 结尾，不推进 offset
     surr_offset=0, read_offset=0      （保持不变，下轮重新解码）

   第 2 轮：收到 token B
     decoded_ids = [A, B]
     read_ids = [A, B] → decode → "你"  （完整了！）
     surr_ids = []     → decode → ""
     new_text = "你" → 正常，推进 offset
     surr_offset=0→2, read_offset=0→2
   ```

6. 计算增量输出：`incremental_output = output_str[sent_offset:]`
7. 构造 `UserReply(uid, incremental_output, finished)` 发往 API Server（`zmq_frontend_addr`）
8. 若 `finished=True`，清理该 uid 的 `DecodeStatus`


### 1.3 ZMQ 通信循环

主循环伪代码：

```
tokenize_worker():
    send_backend  = ZMQ_PUSH → zmq_backend_addr     # → Scheduler
    send_frontend = ZMQ_PUSH → zmq_frontend_addr     # → API Server
    recv_listener = ZMQ_PULL ← addr                   # ← 双向接收

    loop forever:
        # 批量收集消息（至少 1 条，尽量凑到 local_bs 条）
        pending = recv_listener.get()
        while len(pending) < local_bs and queue not empty:
            pending += recv_listener.get()

        # 按类型分流处理
        DetokenizeMsg → detokenize_manager → UserReply      → send_frontend
        TokenizeMsg   → tokenize_manager   → UserMsg        → send_backend
        AbortMsg      →                    → AbortBackendMsg → send_backend
```

关键设计点：
- **Tokenizer 和 Detokenizer 共享同一进程**（默认 `--num-tokenizer 0`），通过消息类型分流
- 可配置 `--num-tokenizer N` 启动独立的 tokenizer 进程（与 detokenizer 分离），提高吞吐
- 批量收集消息（`local_bs`）减少 ZMQ 通信开销
- 单条消息直接发送，多条消息包装为 `BatchBackendMsg` / `BatchFrontendMsg`（优化：单条时解包避免额外层级）

## 2. Scheduler I/O

### 3.1 消息收发

### 3.2 多 rank 同步

## 3. 核心调度循环 (`scheduler.py`)

### 3.1 主循环结构

### 3.2 Overlap Scheduling

### 3.3 Prefill / Decode 调度策略

### 3.4 Batch 准备

### 3.5 前向推理触发

### 3.6 结果处理与请求生命周期

## 4. `SchedulerConfig`

## 5. 离线推理接口 `LLM.generate()`
