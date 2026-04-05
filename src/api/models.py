"""
API数据模型
"""
from typing import List, Optional, Dict, Any, Union
from pydantic import BaseModel, Field


class CompletionRequest(BaseModel):
    """文本补全请求"""
    prompt: Union[str, List[str]]
    max_tokens: Optional[int] = 512
    temperature: Optional[float] = 0.7
    top_p: Optional[float] = 0.9
    top_k: Optional[int] = 50
    frequency_penalty: Optional[float] = 0.0
    presence_penalty: Optional[float] = 0.0
    repetition_penalty: Optional[float] = 1.0
    stop: Optional[List[str]] = None
    logprobs: Optional[int] = None
    echo: Optional[bool] = False
    stream: Optional[bool] = False
    
    class Config:
        schema_extra = {
            "example": {
                "prompt": "中国的首都是",
                "max_tokens": 50,
                "temperature": 0.7,
                "top_p": 0.9
            }
        }


class Choice(BaseModel):
    """选择项"""
    text: str
    index: int
    logprobs: Optional[List[float]] = None
    finish_reason: Optional[str] = None


class Usage(BaseModel):
    """使用统计"""
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class CompletionResponse(BaseModel):
    """文本补全响应"""
    choices: List[Choice]
    model: str
    usage: Usage
    
    class Config:
        schema_extra = {
            "example": {
                "choices": [
                    {
                        "text": "北京",
                        "index": 0,
                        "finish_reason": "length"
                    }
                ],
                "model": "Qwen-7B-Chat",
                "usage": {
                    "prompt_tokens": 5,
                    "completion_tokens": 2,
                    "total_tokens": 7
                }
            }
        }


class Message(BaseModel):
    """聊天消息"""
    role: str  # system, user, assistant
    content: str
    
    class Config:
        schema_extra = {
            "example": {
                "role": "user",
                "content": "你好"
            }
        }


class ChatCompletionRequest(BaseModel):
    """聊天补全请求"""
    messages: List[Message]
    max_tokens: Optional[int] = 512
    temperature: Optional[float] = 0.8
    top_p: Optional[float] = 0.9
    top_k: Optional[int] = 50
    frequency_penalty: Optional[float] = 0.0
    presence_penalty: Optional[float] = 0.0
    repetition_penalty: Optional[float] = 1.0
    stop: Optional[List[str]] = None
    stream: Optional[bool] = False
    
    class Config:
        schema_extra = {
            "example": {
                "messages": [
                    {"role": "system", "content": "你是一个AI助手"},
                    {"role": "user", "content": "你好"}
                ],
                "max_tokens": 100,
                "temperature": 0.8
            }
        }


class ChatChoice(BaseModel):
    """聊天选择项"""
    message: Message
    index: int
    finish_reason: Optional[str] = None


class ChatCompletionResponse(BaseModel):
    """聊天补全响应"""
    choices: List[ChatChoice]
    model: str
    usage: Usage
    
    class Config:
        schema_extra = {
            "example": {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "你好！有什么可以帮助你的吗？"
                        },
                        "index": 0,
                        "finish_reason": "stop"
                    }
                ],
                "model": "Qwen-7B-Chat",
                "usage": {
                    "prompt_tokens": 15,
                    "completion_tokens": 10,
                    "total_tokens": 25
                }
            }
        }


class ModelInfoResponse(BaseModel):
    """模型信息响应"""
    status: str
    model_type: Optional[str] = None
    model_family: Optional[str] = None
    max_model_len: Optional[int] = None
    dtype: Optional[str] = None
    tensor_parallel_size: Optional[int] = None
    gpu_memory_utilization: Optional[float] = None
    engine: Optional[str] = None
    model_config: Optional[Dict[str, Any]] = None
    gpu_stats: Optional[Dict[str, Any]] = None
    
    class Config:
        schema_extra = {
            "example": {
                "status": "loaded",
                "model_type": "qwen",
                "model_family": "qwen",
                "max_model_len": 4096,
                "dtype": "auto",
                "tensor_parallel_size": 1,
                "gpu_memory_utilization": 0.9,
                "engine": "vllm"
            }
        }


class HealthResponse(BaseModel):
    """健康检查响应"""
    status: str  # healthy, unhealthy
    message: str
    model_loaded: bool
    model_info: Optional[Dict[str, Any]] = None
    
    class Config:
        schema_extra = {
            "example": {
                "status": "healthy",
                "message": "服务运行正常",
                "model_loaded": True
            }
        }


class StatsResponse(BaseModel):
    """统计信息响应"""
    total_requests: int
    total_tokens: int
    total_time: float
    avg_latency: float
    tps: float  # Tokens per second
    rps: float  # Requests per second
    timestamp: float
    
    class Config:
        schema_extra = {
            "example": {
                "total_requests": 100,
                "total_tokens": 5000,
                "total_time": 50.5,
                "avg_latency": 0.505,
                "tps": 99.0,
                "rps": 1.98,
                "timestamp": 1678886400.0
            }
        }


class ErrorResponse(BaseModel):
    """错误响应"""
    error: str
    message: str
    type: Optional[str] = None
    details: Optional[Dict[str, Any]] = None
    
    class Config:
        schema_extra = {
            "example": {
                "error": "模型未加载",
                "message": "请先加载模型",
                "type": "RuntimeError"
            }
        }


class BatchCompletionRequest(BaseModel):
    """批量补全请求"""
    requests: List[CompletionRequest]
    
    class Config:
        schema_extra = {
            "example": {
                "requests": [
                    {"prompt": "中国的首都是", "max_tokens": 10},
                    {"prompt": "法国的首都是", "max_tokens": 10}
                ]
            }
        }


class BatchCompletionResponse(BaseModel):
    """批量补全响应"""
    responses: List[CompletionResponse]
    
    class Config:
        schema_extra = {
            "example": {
                "responses": [
                    {
                        "choices": [{"text": "北京", "index": 0}],
                        "model": "Qwen-7B-Chat",
                        "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}
                    },
                    {
                        "choices": [{"text": "巴黎", "index": 0}],
                        "model": "Qwen-7B-Chat",
                        "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}
                    }
                ]
            }
        }