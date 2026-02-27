# 第三阶段：调度与缓存

## 1. Prefill 管理

### 1.1 `PrefillManager` 请求队列

### 1.2 `PrefillAdder` 资源分配

### 1.3 Chunked Prefill 分块逻辑

## 2. Decode 管理

### 2.1 `DecodeManager` 请求集合

### 2.2 Decode batch 调度

### 2.3 Inflight token 预算

## 3. Cache 管理

### 3.1 Page 分配与释放

### 3.2 Prefix cache 匹配

### 3.3 Prefix cache 插入与驱逐

### 3.4 Lazy free 优化

## 4. Page Table 管理 (`TableManager`)

## 5. KV Cache 抽象接口

### 5.1 `BaseKVCachePool`

### 5.2 `BasePrefixCache`

### 5.3 `SizeInfo` / `MatchResult` / `InsertResult`

## 6. Radix Tree 前缀缓存

### 6.1 基数树结构

### 6.2 LRU 驱逐策略

### 6.3 引用计数与锁定

### 6.4 节点分裂与合并

## 7. Naive Cache 对比
