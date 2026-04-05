"""
基础模型抽象类
"""
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional, Union
from dataclasses import dataclass
from vllm import SamplingParams
from vllm.outputs import RequestOutput


@dataclass
class GenerationRequest:
    """生成请求"""
    prompt: Union[str, List[str]]
    max_tokens: int = 512
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 50
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0
    repetition_penalty: float = 1.0
    stop: Optional[List[str]] = None
    logprobs: Optional[int] = None
    echo: bool = False
    stream: bool = False
    stop_token_ids: Optional[List[int]] = None


@dataclass
class GenerationResponse:
    """生成响应"""
    text: str
    tokens: List[int]
    logprobs: Optional[List[float]] = None
    finish_reason: Optional[str] = None
    request_id: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        result = {
            'text': self.text,
            'tokens': self.tokens,
            'finish_reason': self.finish_reason,
            'request_id': self.request_id,
        }
        
        if self.logprobs:
            result['logprobs'] = self.logprobs
        
        if self.metadata:
            result['metadata'] = self.metadata
        
        return result


class BaseModel(ABC):
    """基础模型抽象类"""
    
    def __init__(self, config):
        """初始化
        
        Args:
            config: 配置对象
        """
        self.config = config
        self.model = None
        self.tokenizer = None
        self.sampling_params = None
    
    @abstractmethod
    def load_model(self):
        """加载模型"""
        pass
    
    @abstractmethod
    def unload_model(self):
        """卸载模型"""
        pass
    
    @abstractmethod
    def generate(self, request: GenerationRequest) -> Union[GenerationResponse, List[GenerationResponse]]:
        """生成文本
        
        Args:
            request: 生成请求
            
        Returns:
            生成响应
        """
        pass
    
    def prepare_sampling_params(self, request: GenerationRequest) -> SamplingParams:
        """准备采样参数
        
        Args:
            request: 生成请求
            
        Returns:
            VLLM采样参数
        """
        return SamplingParams(
            temperature=request.temperature,
            top_p=request.top_p,
            top_k=request.top_k,
            frequency_penalty=request.frequency_penalty,
            presence_penalty=request.presence_penalty,
            repetition_penalty=request.repetition_penalty,
            max_tokens=request.max_tokens,
            stop=request.stop,
            stop_token_ids=request.stop_token_ids,
            logprobs=request.logprobs,
            echo=request.echo
        )
    
    def format_response(self, vllm_output: RequestOutput) -> GenerationResponse:
        """格式化VLLM输出
        
        Args:
            vllm_output: VLLM输出
            
        Returns:
            格式化响应
        """
        output = vllm_output.outputs[0]
        
        return GenerationResponse(
            text=output.text,
            tokens=output.token_ids,
            logprobs=output.logprobs,
            finish_reason=output.finish_reason,
            request_id=vllm_output.request_id,
            metadata={
                'prompt_tokens': len(vllm_output.prompt_token_ids),
                'generated_tokens': len(output.token_ids),
                'total_tokens': len(vllm_output.prompt_token_ids) + len(output.token_ids),
                'finish_reason': output.finish_reason,
            }
        )
    
    def batch_generate(self, requests: List[GenerationRequest]) -> List[GenerationResponse]:
        """批量生成
        
        Args:
            requests: 生成请求列表
            
        Returns:
            生成响应列表
        """
        responses = []
        for request in requests:
            response = self.generate(request)
            responses.append(response)
        return responses
    
    def get_model_info(self) -> Dict[str, Any]:
        """获取模型信息
        
        Returns:
            模型信息字典
        """
        if self.model is None:
            return {'status': 'not_loaded'}
        
        return {
            'status': 'loaded',
            'model_type': self.config.model.model_type,
            'max_model_len': self.config.model.max_model_len,
            'dtype': self.config.model.dtype,
            'tensor_parallel_size': self.config.model.tensor_parallel_size,
            'gpu_memory_utilization': self.config.model.gpu_memory_utilization
        }
    
    def validate_request(self, request: GenerationRequest) -> bool:
        """验证请求
        
        Args:
            request: 生成请求
            
        Returns:
            是否有效
        """
        if not request.prompt or (isinstance(request.prompt, str) and not request.prompt.strip()):
            return False
        
        if request.max_tokens <= 0:
            return False
        
        if request.temperature < 0 or request.temperature > 2:
            return False
        
        if request.top_p < 0 or request.top_p > 1:
            return False
        
        if request.top_k < 0:
            return False
        
        if request.frequency_penalty < -2 or request.frequency_penalty > 2:
            return False
        
        if request.presence_penalty < -2 or request.presence_penalty > 2:
            return False
        
        if request.repetition_penalty <= 0 or request.repetition_penalty > 2:
            return False
        
        return True