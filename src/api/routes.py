"""
API路由定义
"""
from typing import List, Optional
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import StreamingResponse
import json

from .models import (
    CompletionRequest,
    CompletionResponse,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ModelInfoResponse,
    HealthResponse
)
from ..models.vllm_engine import VLLMEngine, GenerationRequest
from ..models.qwen_model import QwenModel
from ..utils.logger import setup_logger

logger = setup_logger(__name__)
router = APIRouter()

# 全局引擎实例（由主程序设置）
_engine = None


def set_engine(engine: VLLMEngine):
    """设置全局引擎实例
    
    Args:
        engine: VLLM引擎实例
    """
    global _engine
    _engine = engine


@router.get("/models", response_model=ModelInfoResponse)
async def get_models():
    """获取模型信息"""
    if _engine is None:
        raise HTTPException(status_code=503, detail="模型未加载")
    
    try:
        model_info = _engine.get_model_info()
        return ModelInfoResponse(**model_info)
    except Exception as e:
        logger.error(f"获取模型信息失败: {e}")
        raise HTTPException(status_code=500, detail=f"获取模型信息失败: {e}")


@router.post("/completions", response_model=CompletionResponse)
async def create_completion(request: CompletionRequest):
    """文本补全"""
    if _engine is None:
        raise HTTPException(status_code=503, detail="模型未加载")
    
    try:
        # 准备生成请求
        generation_request = GenerationRequest(
            prompt=request.prompt,
            max_tokens=request.max_tokens,
            temperature=request.temperature,
            top_p=request.top_p,
            top_k=request.top_k,
            frequency_penalty=request.frequency_penalty,
            presence_penalty=request.presence_penalty,
            repetition_penalty=request.repetition_penalty,
            stop=request.stop,
            logprobs=request.logprobs,
            echo=request.echo,
            stream=False
        )
        
        # 执行生成
        response = _engine.generate(generation_request)
        
        # 格式化响应
        if isinstance(response, list):
            # 批量生成
            choices = [
                {
                    "text": r.text,
                    "index": i,
                    "logprobs": r.logprobs,
                    "finish_reason": r.finish_reason
                }
                for i, r in enumerate(response)
            ]
        else:
            # 单个生成
            choices = [{
                "text": response.text,
                "index": 0,
                "logprobs": response.logprobs,
                "finish_reason": response.finish_reason
            }]
        
        return CompletionResponse(
            choices=choices,
            model=_engine.config.model.model_path,
            usage={
                "prompt_tokens": response.metadata['prompt_tokens'] if isinstance(response, list) else response.metadata['prompt_tokens'],
                "completion_tokens": response.metadata['generated_tokens'] if isinstance(response, list) else response.metadata['generated_tokens'],
                "total_tokens": response.metadata['total_tokens'] if isinstance(response, list) else response.metadata['total_tokens']
            }
        )
        
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"文本补全失败: {e}")
        raise HTTPException(status_code=500, detail=f"文本补全失败: {e}")


@router.post("/completions/stream")
async def create_completion_stream(request: CompletionRequest):
    """流式文本补全"""
    if _engine is None:
        raise HTTPException(status_code=503, detail="模型未加载")
    
    try:
        # 准备生成请求
        generation_request = GenerationRequest(
            prompt=request.prompt,
            max_tokens=request.max_tokens,
            temperature=request.temperature,
            top_p=request.top_p,
            top_k=request.top_k,
            frequency_penalty=request.frequency_penalty,
            presence_penalty=request.presence_penalty,
            repetition_penalty=request.repetition_penalty,
            stop=request.stop,
            logprobs=request.logprobs,
            echo=request.echo,
            stream=True
        )
        
        async def generate_stream():
            """生成流式响应"""
            try:
                for response in _engine.stream_generate(generation_request):
                    # 格式化响应
                    chunk = {
                        "choices": [{
                            "text": response.text,
                            "index": 0,
                            "logprobs": response.logprobs,
                            "finish_reason": response.finish_reason
                        }],
                        "model": _engine.config.model.model_path,
                        "usage": {
                            "prompt_tokens": response.metadata['prompt_tokens'],
                            "completion_tokens": response.metadata['generated_tokens'],
                            "total_tokens": response.metadata['total_tokens']
                        }
                    }
                    
                    yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                
                yield "data: [DONE]\n\n"
                
            except Exception as e:
                error_chunk = {
                    "error": str(e),
                    "type": type(e).__name__
                }
                yield f"data: {json.dumps(error_chunk, ensure_ascii=False)}\n\n"
                yield "data: [DONE]\n\n"
        
        return StreamingResponse(
            generate_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no"
            }
        )
        
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"流式文本补全失败: {e}")
        raise HTTPException(status_code=500, detail=f"流式文本补全失败: {e}")


@router.post("/chat/completions", response_model=ChatCompletionResponse)
async def create_chat_completion(request: ChatCompletionRequest):
    """聊天补全"""
    if _engine is None:
        raise HTTPException(status_code=503, detail="模型未加载")
    
    try:
        # 检查是否为Qwen模型
        if not isinstance(_engine, QwenModel):
            # 如果不是QwenModel，回退到普通生成
            prompt = "\n".join([f"{msg['role']}: {msg['content']}" for msg in request.messages])
            prompt += "\nassistant: "
            
            generation_request = GenerationRequest(
                prompt=prompt,
                max_tokens=request.max_tokens,
                temperature=request.temperature,
                top_p=request.top_p,
                top_k=request.top_k,
                frequency_penalty=request.frequency_penalty,
                presence_penalty=request.presence_penalty,
                repetition_penalty=request.repetition_penalty,
                stop=request.stop,
                stream=False
            )
            
            response = _engine.generate(generation_request)
            message_content = response.text
            
        else:
            # 使用Qwen聊天模板
            message_content = _engine.generate_chat(
                messages=request.messages,
                max_tokens=request.max_tokens,
                temperature=request.temperature,
                top_p=request.top_p,
                top_k=request.top_k,
                frequency_penalty=request.frequency_penalty,
                presence_penalty=request.presence_penalty,
                repetition_penalty=request.repetition_penalty,
                stop=request.stop
            ).text
        
        # 格式化响应
        message = {
            "role": "assistant",
            "content": message_content
        }
        
        # 这里简化了usage统计
        usage = {
            "prompt_tokens": 0,
            "completion_tokens": len(message_content),
            "total_tokens": len(message_content)
        }
        
        return ChatCompletionResponse(
            choices=[{
                "message": message,
                "index": 0,
                "finish_reason": "stop"
            }],
            model=_engine.config.model.model_path,
            usage=usage
        )
        
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"聊天补全失败: {e}")
        raise HTTPException(status_code=500, detail=f"聊天补全失败: {e}")


@router.post("/chat/completions/stream")
async def create_chat_completion_stream(request: ChatCompletionRequest):
    """流式聊天补全"""
    if _engine is None:
        raise HTTPException(status_code=503, detail="模型未加载")
    
    try:
        # 检查是否为Qwen模型
        if not isinstance(_engine, QwenModel):
            # 简化处理：非流式
            response = await create_chat_completion(request)
            
            async def simple_stream():
                """简单流式响应"""
                chunk = {
                    "choices": [{
                        "delta": {"content": response.choices[0].message.content},
                        "index": 0,
                        "finish_reason": "stop"
                    }],
                    "model": response.model,
                    "usage": response.usage
                }
                yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                yield "data: [DONE]\n\n"
            
            return StreamingResponse(
                simple_stream(),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                    "X-Accel-Buffering": "no"
                }
            )
        
        # TODO: 实现真正的流式聊天补全
        # 这里需要调用VLLM的流式API
        
        raise HTTPException(status_code=501, detail="流式聊天补全暂未实现")
        
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"流式聊天补全失败: {e}")
        raise HTTPException(status_code=500, detail=f"流式聊天补全失败: {e}")


@router.get("/stats")
async def get_stats():
    """获取统计信息"""
    if _engine is None:
        raise HTTPException(status_code=503, detail="模型未加载")
    
    try:
        stats = _engine.get_stats()
        return stats
    except Exception as e:
        logger.error(f"获取统计信息失败: {e}")
        raise HTTPException(status_code=500, detail=f"获取统计信息失败: {e}")


@router.post("/stats/reset")
async def reset_stats():
    """重置统计信息"""
    if _engine is None:
        raise HTTPException(status_code=503, detail="模型未加载")
    
    try:
        _engine.reset_stats()
        return {"message": "统计信息已重置"}
    except Exception as e:
        logger.error(f"重置统计信息失败: {e}")
        raise HTTPException(status_code=500, detail=f"重置统计信息失败: {e}")


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """健康检查"""
    if _engine is None:
        return HealthResponse(
            status="unhealthy",
            message="模型未加载",
            model_loaded=False
        )
    
    try:
        # 检查模型状态
        model_info = _engine.get_model_info()
        model_loaded = model_info.get('status') == 'loaded'
        
        if model_loaded:
            return HealthResponse(
                status="healthy",
                message="服务运行正常",
                model_loaded=True,
                model_info=model_info
            )
        else:
            return HealthResponse(
                status="unhealthy",
                message="模型加载异常",
                model_loaded=False,
                model_info=model_info
            )
            
    except Exception as e:
        return HealthResponse(
            status="unhealthy",
            message=f"健康检查失败: {e}",
            model_loaded=False
        )