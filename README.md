# 本地Qwen大模型VLLM推理框架

这是一个基于VLLM框架的本地Qwen大模型推理服务，支持高效的批量推理和API服务。

## 特性

- 🚀 基于VLLM框架的高性能推理
- 🔧 支持本地Qwen系列模型（如Qwen-7B、Qwen-14B等）
- 📦 完整的项目结构和配置管理
- 🌐 RESTful API接口
- 📊 实时推理监控和日志记录
- 🔌 可扩展的插件系统

## 项目结构

```
.
├── src/                    # 源代码目录
│   ├── models/            # 模型相关代码
│   ├── api/               # API接口
│   ├── utils/             # 工具函数
│   └── config.py          # 配置文件
├── scripts/               # 脚本目录
├── logs/                  # 日志目录
├── models/                # 模型存放目录（建议软链接）
├── requirements.txt       # Python依赖
├── main.py                # 主程序入口
└── docker-compose.yml     # Docker编排配置
```

## 快速开始

### 1. 环境准备

```bash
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

下载Qwen模型到本地，建议放在 `models/` 目录：

```bash
# 创建模型目录
mkdir -p models

# 下载Qwen模型（示例）
# 请从HuggingFace或其他渠道下载模型文件
# 模型结构应该包含：
# - config.json
# - model-00001-of-000xx.safetensors
# - tokenizer.json
# - tokenizer_config.json
# - 其他必需文件
```

### 3. 配置

编辑 `src/config.py` 文件，设置模型路径和其他参数。

### 4. 运行服务

```bash
# 启动推理服务
python main.py --model models/Qwen-7B-Chat

# 或使用API模式
python main.py --model models/Qwen-7B-Chat --api
```

### 5. 访问API

服务启动后，可以访问：

- API文档：http://localhost:8000/docs
- 推理端点：http://localhost:8000/v1/completions
- 流式端点：http://localhost:8000/v1/completions/stream

## API接口

### 文本补全
```
POST /v1/completions
{
    "prompt": "中国的首都是",
    "max_tokens": 50,
    "temperature": 0.7
}
```

### 对话
```
POST /v1/chat/completions
{
    "messages": [
        {"role": "system", "content": "你是一个AI助手"},
        {"role": "user", "content": "你好"}
    ],
    "max_tokens": 100,
    "temperature": 0.8
}
```

## 配置选项

可以通过命令行参数或环境变量配置：

| 参数 | 描述 | 默认值 |
|------|------|--------|
| --model | 模型路径 | 必填 |
| --api-port | API端口 | 8000 |
| --max-model-len | 最大模型长度 | 4096 |
| --tensor-parallel-size | Tensor并行度 | 1 |
| --gpu-memory-utilization | GPU内存利用率 | 0.9 |
| --dtype | 数据类型 | auto |

## 高级功能

- 批处理推理：支持同时处理多个请求
- 流式输出：支持实时流式响应
- 模型监控：实时监控GPU使用情况和推理性能
- 日志记录：详细的推理日志和错误日志

## 开发

### 代码结构说明

- `src/models/vllm_engine.py`: VLLM引擎封装
- `src/api/server.py`: FastAPI服务器
- `src/api/routes.py`: API路由定义
- `src/utils/logger.py`: 日志工具
- `src/utils/validator.py`: 数据验证

### 扩展自定义模型

1. 在 `src/models/` 目录下创建新的模型类
2. 继承 `BaseModel` 基类
3. 实现 `load_model()` 和 `inference()` 方法
4. 在配置文件中注册模型

## 性能优化建议

1. 使用适当的GPU配置
2. 调整批处理大小以获得最佳吞吐量
3. 使用FP16或INT8量化减少内存使用
4. 启用Tensor并行以支持更大模型

## 故障排除

### 常见问题

1. **内存不足**
   - 减小批处理大小
   - 降低最大序列长度
   - 使用量化版本

2. **模型加载失败**
   - 检查模型文件完整性
   - 确认transformers版本兼容性
   - 验证CUDA/cuDNN版本

3. **推理速度慢**
   - 检查GPU使用率
   - 调整VLLM参数
   - 使用更合适的dtype

## 许可证

MIT License"# VLLM-Test" 
