# 第六阶段：底层实现

## 1. Attention 后端抽象

### 1.1 `BaseAttnMetadata`

### 1.2 `BaseAttnBackend`

### 1.3 `HybridBackend`

## 2. Flash Attention 后端

### 2.1 Paged KV Cache 支持

### 2.2 CUDA Graph Capture / Replay

### 2.3 FA3 / FA4 兼容

## 3. FlashInfer 后端

### 3.1 Prefill Wrapper

### 3.2 Decode Wrapper

### 3.3 CUDA Graph 支持

### 3.4 Tensor Core 模式

## 4. MHA KV Cache 池

### 4.1 内存布局

### 4.2 `store_cache` 写入

## 5. 分布式通信

### 5.1 `TorchDistributedImpl`

### 5.2 `PyNCCLDistributedImpl`

### 5.3 `DistributedCommunicator`

### 5.4 `DistributedInfo`
