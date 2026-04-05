"""
Qwen2模型专用类
"""
from typing import List, Dict, Any, Optional
from .qwen_model import QwenModel
from ..utils.logger import setup_logger

logger = setup_logger(__name__)


class Qwen2Model(QwenModel):
    """Qwen2模型专用类（继承自QwenModel）"""
    
    def __init__(self, config):
        """初始化Qwen2模型
        
        Args:
            config: 配置对象
        """
        super().__init__(config)
        self.model_family = "qwen2"
    
    def apply_chat_template(self, messages: List[Dict[str, str]]) -> str:
        """应用Qwen2聊天模板
        
        Args:
            messages: 消息列表
            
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
                logger.warning(f"应用Qwen2聊天模板失败: {e}")
        
        # Qwen2的默认聊天模板
        prompt = ""
        for message in messages:
            role = message['role']
            content = message['content']
            
            if role == 'system':
                prompt += f"<|im_start|>system\n{content}<|im_end|>\n"
            elif role == 'user':
                prompt += f"<|im_start|>user\n{content}<|im_end|>\n"
            elif role == 'assistant':
                prompt += f"<|im_start|>assistant\n{content}<|im_end|>\n"
        
        prompt += "<|im_start|>assistant\n"
        return prompt
    
    def _clean_response(self, text: str) -> str:
        """清理Qwen2回复文本
        
        Args:
            text: 原始文本
            
        Returns:
            清理后的文本
        """
        # 移除Qwen2特殊标记
        clean_text = text
        for marker in ['<|im_start|>', '<|im_end|>']:
            clean_text = clean_text.replace(marker, '')
        
        # 移除常见的开始标记
        if clean_text.startswith('assistant'):
            clean_text = clean_text[len('assistant'):]
        
        # 移除开头和结尾的空白
        clean_text = clean_text.strip()
        
        return clean_text
    
    def get_model_info(self) -> Dict[str, Any]:
        """获取Qwen2模型信息
        
        Returns:
            模型信息字典
        """
        info = super().get_model_info()
        info.update({
            'model_family': 'qwen2',
            'description': 'Qwen2系列模型（第二代Qwen模型）',
        })
        return info