"""
VLLM引擎封装
"""
import time
import threading
from typing import List, Dict, Any, Optional, Union
from contextlib import contextmanager

from vllm import LLM, SamplingParams
from vllm.outputs import RequestOutput

from .base_model import BaseModel, GenerationRequest, GenerationResponse
from ..utils.logger import setup_logger

logger = setup_logger(__name__)


class VLLMEngine(BaseModel):
    """VLLM引擎封装类"""
    
    def __init__(self, config):
        """初始化VLLM引擎
        
        Args:
            config: 配置对象
        """
        super().__init__(config)
        self.llm = None
        self._lock = threading.RLock()
        self._stats = {
            'total_requests': 0,
            'total_tokens': 0,
            'total_time': 0.0,
            'avg_latency': 0.0
        }
    
    def load_model(self):
        """加载模型"""
        with self._lock:
            if self.llm is not None:
                logger.warning("模型已经加载")
                return
            
            logger.info(f"开始加载模型: {self.config.model.model_path}")
            start_time = time.time()
            
            try:
                # 准备VLLM参数
                vllm_params = {
                    'model': self.config.model.model_path,
                    'trust_remote_code': self.config.model.trust_remote_code,
                    'max_model_len': self.config.model.max_model_len,
                    'tensor_parallel_size': self.config.model.tensor_parallel_size,
                    'gpu_memory_utilization': self.config.model.gpu_memory_utilization,
                    'dtype': self.config.model.dtype,
                    'enforce_eager': self.config.model.enforce_eager,
                    'max_context_len_to_capture': self.config.model.max_context_len_to_capture,
                }
                
                # 添加可选参数
                if self.config.model.revision:
                    vllm_params['revision'] = self.config.model.revision
                
                if self.config.model.download_dir:
                    vllm_params['download_dir'] = self.config.model.download_dir
                
                if self.config.model.quantization:
                    vllm_params['quantization'] = self.config.model.quantization
                
                # 初始化LLM
                self.llm = LLM(**vllm_params)
                
                # 更新采样参数
                self.sampling_params = SamplingParams(
                    temperature=self.config.model.temperature,
                    top_p=self.config.model.top_p,
                    top_k=self.config.model.top_k,
                    frequency_penalty=self.config.model.frequency_penalty,
                    presence_penalty=self.config.model.presence_penalty,
                    repetition_penalty=self.config.model.repetition_penalty,
                    max_tokens=self.config.model.max_tokens,
                    stop=self.config.model.stop,
                    logprobs=self.config.model.logprobs
                )
                
                load_time = time.time() - start_time
                logger.info(f"模型加载完成，耗时: {load_time:.2f}秒")
                logger.info(f"模型配置: {vllm_params}")
                
            except Exception as e:
                logger.error(f"模型加载失败: {e}")
                self.llm = None
                raise
    
    def unload_model(self):
        """卸载模型"""
        with self._lock:
            if self.llm is None:
                logger.warning("模型未加载")
                return
            
            logger.info("正在卸载模型...")
            # VLLM会自动清理资源
            self.llm = None
            self.model = None
            self.tokenizer = None
            logger.info("模型卸载完成")
    
    def generate(self, request: GenerationRequest) -> Union[GenerationResponse, List[GenerationResponse]]:
        """生成文本
        
        Args:
            request: 生成请求
            
        Returns:
            生成响应
        """
        # 验证请求
        if not self.validate_request(request):
            raise ValueError("无效的请求参数")
        
        with self._lock:
            if self.llm is None:
                raise RuntimeError("模型未加载，请先调用load_model()")
            
            start_time = time.time()
            
            try:
                # 准备采样参数
                sampling_params = self.prepare_sampling_params(request)
                
                # 执行推理
                prompts = [request.prompt] if isinstance(request.prompt, str) else request.prompt
                outputs = self.llm.generate(prompts, sampling_params)
                
                # 处理结果
                if isinstance(request.prompt, str):
                    response = self.format_response(outputs[0])
                else:
                    response = [self.format_response(output) for output in outputs]
                
                # 更新统计信息
                self._update_stats(start_time, response)
                
                return response
                
            except Exception as e:
                logger.error(f"推理失败: {e}")
                raise
    
    def _update_stats(self, start_time: float, response: Union[GenerationResponse, List[GenerationResponse]]):
        """更新统计信息
        
        Args:
            start_time: 开始时间
            response: 响应结果
        """
        latency = time.time() - start_time
        
        if isinstance(response, list):
            total_tokens = sum(r.metadata['total_tokens'] for r in response if r.metadata)
            self._stats['total_requests'] += len(response)
        else:
            total_tokens = response.metadata['total_tokens'] if response.metadata else 0
            self._stats['total_requests'] += 1
        
        self._stats['total_tokens'] += total_tokens
        self._stats['total_time'] += latency
        
        # 计算平均延迟
        if self._stats['total_requests'] > 0:
            self._stats['avg_latency'] = self._stats['total_time'] / self._stats['total_requests']
    
    def stream_generate(self, request: GenerationRequest):
        """流式生成
        
        Args:
            request: 生成请求
            
        Yields:
            流式输出
        """
        # 验证请求
        if not self.validate_request(request):
            raise ValueError("无效的请求参数")
        
        with self._lock:
            if self.llm is None:
                raise RuntimeError("模型未加载，请先调用load_model()")
            
            # 准备采样参数
            sampling_params = self.prepare_sampling_params(request)
            
            # 执行流式推理
            prompts = [request.prompt] if isinstance(request.prompt, str) else request.prompt
            
            for output in self.llm.generate(prompts, sampling_params, stream=True):
                for finished_request in output.finished:
                    yield self.format_response(finished_request)
    
    def batch_generate_with_vllm(self, prompts: List[str], sampling_params: Optional[SamplingParams] = None) -> List[RequestOutput]:
        """使用VLLM进行批量生成
        
        Args:
            prompts: 提示词列表
            sampling_params: 采样参数
            
        Returns:
            VLLM输出列表
        """
        with self._lock:
            if self.llm is None:
                raise RuntimeError("模型未加载，请先调用load_model()")
            
            if sampling_params is None:
                sampling_params = self.sampling_params
            
            start_time = time.time()
            outputs = self.llm.generate(prompts, sampling_params)
            
            # 更新统计
            total_tokens = sum(len(output.prompt_token_ids) + len(output.outputs[0].token_ids) for output in outputs)
            latency = time.time() - start_time
            
            self._stats['total_requests'] += len(prompts)
            self._stats['total_tokens'] += total_tokens
            self._stats['total_time'] += latency
            
            if self._stats['total_requests'] > 0:
                self._stats['avg_latency'] = self._stats['total_time'] / self._stats['total_requests']
            
            return outputs
    
    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息
        
        Returns:
            统计信息字典
        """
        with self._lock:
            return {
                **self._stats,
                'tps': self._stats['total_tokens'] / self._stats['total_time'] if self._stats['total_time'] > 0 else 0,
                'rps': self._stats['total_requests'] / self._stats['total_time'] if self._stats['total_time'] > 0 else 0,
                'timestamp': time.time()
            }
    
    def reset_stats(self):
        """重置统计信息"""
        with self._lock:
            self._stats = {
                'total_requests': 0,
                'total_tokens': 0,
                'total_time': 0.0,
                'avg_latency': 0.0
            }
    
    @contextmanager
    def inference_context(self):
        """推理上下文管理器"""
        try:
            yield self
        finally:
            # 可以在这里添加清理逻辑
            pass
    
    def get_model_info(self) -> Dict[str, Any]:
        """获取模型信息
        
        Returns:
            模型信息字典
        """
        info = super().get_model_info()
        
        if self.llm is not None:
            info.update({
                'engine': 'vllm',
                'model_config': self.llm.get_model_config(),
                'gpu_stats': self.llm.get_gpu_stats(),
            })
        
        return info
    
    def __enter__(self):
        """上下文管理器进入"""
        self.load_model()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """上下文管理器退出"""
        self.unload_model()