# 第四阶段：推理引擎

## 1. `EngineConfig`

## 2. Engine 核心

### 2.1 模型加载

### 2.2 KV Cache 分配

### 2.3 Page Table 初始化

### 2.4 Attention / MoE Backend 创建

### 2.5 分布式通信初始化

### 2.6 `forward_batch` 推理流程

## 3. CUDA Graph

### 3.1 `GraphRunner` 结构

### 3.2 `GraphCaptureBuffer`

### 3.3 Graph 捕获流程

### 3.4 Graph Replay 加速

## 4. 采样

### 4.1 `Sampler` 参数准备

### 4.2 Greedy 采样

### 4.3 Top-k / Top-p 采样

### 4.4 FlashInfer Sampling API
