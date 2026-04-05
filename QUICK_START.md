# 快速开始指南

## 项目概述

这是一个基于VLLM框架的本地Qwen大模型推理服务，提供高性能的文本生成和聊天功能。

## 五分钟快速开始

### 1. 环境准备

```bash
# 克隆或下载项目
# 进入项目目录
cd Learn

# 创建虚拟环境
python -m venv venv

# 激活虚拟环境
# Windows
venv\Scripts\activate
# Linux/Mac
source venv/bin/activate

# 安装依赖
pip install -r requirements.txt
```

### 2. 下载模型

```bash
# 使用脚本下载模型（示例：Qwen-7B-Chat）
python scripts/download_model.py --model Qwen/Qwen-7B-Chat --output models/Qwen-7B-Chat

# 或者手动下载模型到 models/ 目录
# 模型应包含：config.json, model.safetensors, tokenizer.json 等文件
```

### 3. 启动服务

```bash
# 方式1：交互式模式
python main.py --model models/Qwen-7B-Chat

# 方式2：API服务模式
python main.py --model models/Qwen-7B-Chat --api

# 方式3：使用配置文件
python main.py --config config.yaml --api
```

### 4. 测试服务

```bash
# 运行API测试
python scripts/test_api.py

# 或使用curl测试
curl http://localhost:8000/health
curl http://localhost:8000/v1/models
```

## 核心功能

### 1. 文本补全
```python
import requests

response = requests.post("http://localhost:8000/v1/completions", json={
    "prompt": "中国的首都是",
    "max_tokens": 50,
    "temperature": 0.7
})
```

### 2. 聊天对话
```python
import requests

response = requests.post("http://localhost:8000/v1/chat/completions", json={
    "messages": [
        {"role": "system", "content": "你是一个AI助手"},
        {"role": "user", "content": "你好"}
    ],
    "max_tokens": 100,
    "temperature": 0.8
})
```

### 3. 批量处理
```python
import requests

response = requests.post("http://localhost:8000/v1/completions", json={
    "prompt": [
        "问题1",
        "问题2",
        "问题3"
    ],
    "max_tokens": 50
})
```

## 配置说明

### 主要配置项

1. **模型配置** (`config.yaml` 中的 `model` 部分)
   - `model_path`: 模型路径
   - `max_model_len`: 最大模型长度
   - `tensor_parallel_size`: GPU并行数
   - `gpu_memory_utilization`: GPU内存利用率

2. **推理参数**
   - `max_tokens`: 最大生成token数
   - `temperature`: 温度（控制随机性）
   - `top_p`: Top-p采样
   - `frequency_penalty`: 频率惩罚

3. **服务器配置**
   - `api_port`: API端口（默认: 8000）
   - `log_level`: 日志级别

### 命令行参数

```bash
# 基本用法
python main.py --model <模型路径>

# 完整参数
python main.py \
  --model models/Qwen-7B-Chat \
  --api \
  --api-port 8000 \
  --max-model-len 4096 \
  --tensor-parallel-size 1 \
  --gpu-memory-utilization 0.9 \
  --dtype float16
```

## 性能优化

### GPU配置
- 单GPU: `--tensor-parallel-size 1`
- 多GPU: `--tensor-parallel-size 2` (2个GPU)

### 内存优化
- 降低 `max_model_len` 以减少内存使用
- 使用量化模型 (`--quantization awq`)
- 调整 `gpu_memory_utilization`

### 性能调优
- 调整批处理大小
- 使用合适的 `dtype` (float16/bfloat16)
- 启用 `enforce_eager` 模式（兼容性）

## 常见问题

### 1. 内存不足
- 解决方案：减小 `max_model_len`，使用量化模型，降低批处理大小

### 2. 模型加载失败
- 检查模型文件完整性
- 确认CUDA/cuDNN版本
- 检查磁盘空间

### 3. 推理速度慢
- 检查GPU使用率
- 调整VLLM参数
- 使用更合适的dtype

### 4. API连接失败
- 检查服务是否启动
- 检查防火墙设置
- 确认端口是否被占用

## 监控和调试

### 日志查看
```bash
# 查看实时日志
tail -f logs/vllm_service.log

# 设置日志级别
python main.py --model <模型路径> --log-level DEBUG
```

### 性能监控
```bash
# 运行基准测试
python scripts/benchmark.py

# 查看统计信息
curl http://localhost:8000/v1/stats
```

### 健康检查
```bash
curl http://localhost:8000/health
```

## 扩展开发

### 添加新模型
1. 在 `src/models/` 创建新模型类
2. 继承 `BaseModel` 基类
3. 实现 `load_model()` 和 `generate()` 方法
4. 在配置中注册模型类型

### 自定义API端点
1. 在 `src/api/routes.py` 添加新路由
2. 在 `src/api/models.py` 定义数据模型
3. 实现业务逻辑

### 集成外部系统
- 数据库：添加数据库连接和模型
- 缓存：集成Redis等缓存系统
- 消息队列：集成Kafka/RabbitMQ

## 生产部署

### Docker部署
```bash
# 构建镜像
docker build -t vllm-qwen .

# 运行容器
docker run -p 8000:8000 \
  -v ./models:/app/models \
  -v ./logs:/app/logs \
  vllm-qwen
```

### Docker Compose
```bash
# 启动所有服务
docker-compose up -d

# 查看日志
docker-compose logs -f
```

### 云部署
- AWS: 使用ECS/EKS
- Azure: 使用AKS
- GCP: 使用GKE
- 阿里云: 使用ACK

## 安全建议

### 1. 访问控制
- 设置API密钥认证
- 限制访问IP
- 启用HTTPS

### 2. 输入验证
- 验证请求参数
- 限制输入长度
- 过滤敏感内容

### 3. 资源限制
- 设置请求频率限制
- 限制并发连接数
- 监控资源使用

## 获取帮助

### 文档
- `README.md`: 完整项目文档
- `examples/`: 使用示例
- `scripts/`: 工具脚本

### 问题反馈
1. 查看日志文件
2. 检查配置参数
3. 参考示例代码
4. 搜索常见问题

## 下一步

### 学习资源
1. 阅读 `examples/` 中的示例代码
2. 运行 `scripts/test_api.py` 熟悉API
3. 查看 `src/` 目录下的源代码

### 实践项目
1. 实现一个聊天机器人
2. 构建文本生成应用
3. 集成到现有系统中

### 性能优化
1. 调整模型参数
2. 测试不同硬件配置
3. 优化批处理策略