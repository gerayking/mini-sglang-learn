# 第七阶段：辅助模块与测试

## 1. 环境变量管理 (`env.py`)

## 2. 工具模块 (`utils/`)

### 2.1 Logger

### 2.2 ZMQ 封装

### 2.3 Torch 工具

### 2.4 HuggingFace 工具

## 3. CUDA Kernel (`kernel/`)

### 3.1 TVM-FFI 绑定

### 3.2 JIT 编译 (index.cu, store.cu)

### 3.3 PyNCCL 封装

### 3.4 Radix C++ 实现

### 3.5 Triton Fused MoE

## 4. 测试覆盖

### 4.1 core/ (scheduler, cache 分配)

### 4.2 kernel/ (通信, 索引, 存储, 张量)

### 4.3 misc/ (序列化)
