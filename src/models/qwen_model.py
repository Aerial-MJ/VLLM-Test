"""
Qwen模型专用类
"""
from typing import List, Dict, Any, Optional, Union
import torch

from .base_model import BaseModel, GenerationRequest, GenerationResponse
from ..utils.logger import setup_logger

logger = setup_logger(__name__)


class QwenModel(BaseModel):
    """Qwen模型专用类"""
    
    def __init__(self, config):
        """初始化Qwen模型
        
        Args:
            config: 配置对象
        """
        super().__init__(config)
        self.chat_template = None
        self.special_tokens = {}
    
    def load_model(self):
        """加载Qwen模型"""
        # 这里可以添加Qwen特定的加载逻辑
        logger.info(f"加载Qwen模型: {self.config.model.model_path}")
        
        # 调用父类方法加载VLLM引擎
        super().load_model()
        
        # 获取tokenizer以设置特殊token
        if hasattr(self.llm, 'get_tokenizer'):
            tokenizer = self.llm.get_tokenizer()
            if tokenizer:
                self.tokenizer = tokenizer
                self._setup_special_tokens()
    
    def _setup_special_tokens(self):
        """设置特殊token"""
        if self.tokenizer:
            # Qwen的特殊token
            self.special_tokens = {
                'bos_token': getattr(self.tokenizer, 'bos_token', None),
                'eos_token': getattr(self.tokenizer, 'eos_token', None),
                'pad_token': getattr(self.tokenizer, 'pad_token', None),
                'sep_token': getattr(self.tokenizer, 'sep_token', None),
                'cls_token': getattr(self.tokenizer, 'cls_token', None),
                'mask_token': getattr(self.tokenizer, 'mask_token', None),
                'additional_special_tokens': getattr(self.tokenizer, 'additional_special_tokens', []),
            }
            
            logger.info(f"Qwen特殊token: {self.special_tokens}")
    
    def apply_chat_template(self, messages: List[Dict[str, str]]) -> str:
        """应用聊天模板
        
        Args:
            messages: 消息列表，格式为 [{"role": "user", "content": "..."}, ...]
            
        Returns:
            格式化后的提示词
        """
        if self.tokenizer and hasattr(self.tokenizer, 'apply_chat_template'):
            try:
                prompt = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True
                )
                return prompt
            except Exception as e:
                logger.warning(f"应用聊天模板失败: {e}")
        
        # 默认的Qwen聊天模板
        prompt = ""
        for message in messages:
            role = message['role']
            content = message['content']
            
            if role == 'system':
                prompt += f"<|system|>\n{content}\n"
            elif role == 'user':
                prompt += f"<|user|>\n{content}\n"
            elif role == 'assistant':
                prompt += f"<|assistant|>\n{content}\n"
        
        prompt += "<|assistant|>\n"
        return prompt
    
    def generate_chat(self, messages: List[Dict[str, str]], **kwargs) -> GenerationResponse:
        """生成聊天回复
        
        Args:
            messages: 消息列表
            **kwargs: 其他生成参数
            
        Returns:
            生成响应
        """
        # 准备提示词
        prompt = self.apply_chat_template(messages)
        
        # 准备请求
        request = GenerationRequest(
            prompt=prompt,
            **{k: v for k, v in kwargs.items() if k in GenerationRequest.__dataclass_fields__}
        )
        
        # 生成回复
        response = super().generate(request)
        
        # 清理回复（移除Qwen特殊标记）
        if isinstance(response, GenerationResponse):
            response.text = self._clean_response(response.text)
        elif isinstance(response, list):
            for r in response:
                r.text = self._clean_response(r.text)
        
        return response
    
    def _clean_response(self, text: str) -> str:
        """清理回复文本
        
        Args:
            text: 原始文本
            
        Returns:
            清理后的文本
        """
        # 移除Qwen特殊标记
        clean_text = text
        for marker in ['<|im_start|>', '<|im_end|>', '<|system|>', '<|user|>', '<|assistant|>']:
            clean_text = clean_text.replace(marker, '')
        
        # 移除开头和结尾的空白
        clean_text = clean_text.strip()
        
        return clean_text
    
    def get_model_info(self) -> Dict[str, Any]:
        """获取模型信息
        
        Returns:
            模型信息字典
        """
        info = super().get_model_info()
        info.update({
            'model_family': 'qwen',
            'special_tokens': self.special_tokens,
            'has_chat_template': self.chat_template is not None,
        })
        
        # 添加模型详细信息
        if self.llm is not None:
            try:
                model_config = self.llm.get_model_config()
                if hasattr(model_config, 'get_hidden_size'):
                    info['hidden_size'] = model_config.get_hidden_size()
                if hasattr(model_config, 'get_num_attention_heads'):
                    info['num_attention_heads'] = model_config.get_num_attention_heads()
                if hasattr(model_config, 'get_num_layers'):
                    info['num_layers'] = model_config.get_num_layers()
            except:
                pass
        
        return info
    
    def validate_request(self, request: GenerationRequest) -> bool:
        """验证请求（Qwen特定）
        
        Args:
            request: 生成请求
            
        Returns:
            是否有效
        """
        # 基础验证
        if not super().validate_request(request):
            return False
        
        # Qwen特定验证
        if isinstance(request.prompt, str):
            prompt_len = len(request.prompt)
        else:
            prompt_len = max(len(p) for p in request.prompt)
        
        # 检查提示词长度
        max_len = self.config.model.max_model_len - request.max_tokens
        if prompt_len > max_len:
            logger.warning(f"提示词过长: {prompt_len} > {max_len}")
            return False
        
        return True
    
    def batch_chat_generate(self, messages_list: List[List[Dict[str, str]]], **kwargs) -> List[GenerationResponse]:
        """批量聊天生成
        
        Args:
            messages_list: 消息列表的列表
            **kwargs: 其他生成参数
            
        Returns:
            生成响应列表
        """
        # 准备提示词列表
        prompts = [self.apply_chat_template(messages) for messages in messages_list]
        
        # 准备请求
        request = GenerationRequest(
            prompt=prompts,
            **{k: v for k, v in kwargs.items() if k in GenerationRequest.__dataclass_fields__}
        )
        
        # 批量生成
        responses = super().generate(request)
        
        # 清理回复
        if isinstance(responses, list):
            for response in responses:
                response.text = self._clean_response(response.text)
        elif isinstance(responses, GenerationResponse):
            responses.text = self._clean_response(responses.text)
            responses = [responses]
        
        return responses
    
    def set_generation_config(self, **kwargs):
        """设置生成配置
        
        Args:
            **kwargs: 生成参数
        """
        for key, value in kwargs.items():
            if hasattr(self.config.model, key):
                setattr(self.config.model, key, value)
        
        # 更新采样参数
        self.sampling_params = self.prepare_sampling_params(
            GenerationRequest(
                prompt="",
                max_tokens=self.config.model.max_tokens,
                temperature=self.config.model.temperature,
                top_p=self.config.model.top_p,
                top_k=self.config.model.top_k,
                frequency_penalty=self.config.model.frequency_penalty,
                presence_penalty=self.config.model.presence_penalty,
                repetition_penalty=self.config.model.repetition_penalty,
                stop=self.config.model.stop,
                logprobs=self.config.model.logprobs
            )
        )