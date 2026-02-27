# 第五阶段：模型与计算层

## 1. 模型配置

### 1.1 `ModelConfig`

### 1.2 `RotaryConfig`

## 2. 模型实现

### 2.1 Llama (`LlamaDecoderLayer`, `LlamaModel`, `LlamaForCausalLM`)

### 2.2 Qwen3 (与 Llama 差异：QK Norm)

### 2.3 Qwen3 MoE (MLP → MoE 替换)

## 3. 权重加载

### 3.1 Safetensors 加载

### 3.2 TP 分片 (shard)

### 3.3 QKV / GateUp 合并 (merge)

## 4. 计算层

### 4.1 Attention 层 (QKV 分割、RoPE、Backend 调用)

### 4.2 TP 并行线性层

#### 4.2.1 `LinearColParallelMerged`

#### 4.2.2 `LinearRowParallel`

#### 4.2.3 `LinearQKVMerged`

### 4.3 MoE 层 (路由 + 专家计算)
