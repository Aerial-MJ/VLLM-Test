"""
数据验证工具
"""
import re
from typing import List, Dict, Any, Optional, Union
from enum import Enum


class ValidationError(Exception):
    """验证错误异常"""
    def __init__(self, message: str, field: str = None, value: Any = None):
        self.message = message
        self.field = field
        self.value = value
        super().__init__(self.message)


class ModelType(Enum):
    """模型类型枚举"""
    QWEN = "qwen"
    QWEN2 = "qwen2"
    QWEN_VL = "qwen-vl"
    CUSTOM = "custom"


class Validator:
    """数据验证器"""
    
    @staticmethod
    def validate_string(value: str, field_name: str, 
                       min_length: int = 1, 
                       max_length: int = 10000,
                       allow_empty: bool = False) -> str:
        """验证字符串
        
        Args:
            value: 字符串值
            field_name: 字段名称
            min_length: 最小长度
            max_length: 最大长度
            allow_empty: 是否允许空字符串
            
        Returns:
            验证后的字符串
            
        Raises:
            ValidationError: 验证失败
        """
        if value is None:
            raise ValidationError(f"{field_name}不能为空", field_name, value)
        
        if not isinstance(value, str):
            raise ValidationError(f"{field_name}必须是字符串", field_name, value)
        
        if not allow_empty and not value.strip():
            raise ValidationError(f"{field_name}不能为空字符串", field_name, value)
        
        if len(value) < min_length:
            raise ValidationError(
                f"{field_name}长度不能小于{min_length}个字符", 
                field_name, value
            )
        
        if len(value) > max_length:
            raise ValidationError(
                f"{field_name}长度不能大于{max_length}个字符", 
                field_name, value
            )
        
        return value.strip() if not allow_empty else value
    
    @staticmethod
    def validate_integer(value: int, field_name: str,
                        min_value: int = 1,
                        max_value: int = 1000000) -> int:
        """验证整数
        
        Args:
            value: 整数值
            field_name: 字段名称
            min_value: 最小值
            max_value: 最大值
            
        Returns:
            验证后的整数
            
        Raises:
            ValidationError: 验证失败
        """
        if value is None:
            raise ValidationError(f"{field_name}不能为空", field_name, value)
        
        if not isinstance(value, int):
            try:
                value = int(value)
            except (ValueError, TypeError):
                raise ValidationError(f"{field_name}必须是整数", field_name, value)
        
        if value < min_value:
            raise ValidationError(
                f"{field_name}不能小于{min_value}", 
                field_name, value
            )
        
        if value > max_value:
            raise ValidationError(
                f"{field_name}不能大于{max_value}", 
                field_name, value
            )
        
        return value
    
    @staticmethod
    def validate_float(value: float, field_name: str,
                      min_value: float = 0.0,
                      max_value: float = 2.0) -> float:
        """验证浮点数
        
        Args:
            value: 浮点数值
            field_name: 字段名称
            min_value: 最小值
            max_value: 最大值
            
        Returns:
            验证后的浮点数
            
        Raises:
            ValidationError: 验证失败
        """
        if value is None:
            raise ValidationError(f"{field_name}不能为空", field_name, value)
        
        try:
            value = float(value)
        except (ValueError, TypeError):
            raise ValidationError(f"{field_name}必须是数字", field_name, value)
        
        if value < min_value:
            raise ValidationError(
                f"{field_name}不能小于{min_value}", 
                field_name, value
            )
        
        if value > max_value:
            raise ValidationError(
                f"{field_name}不能大于{max_value}", 
                field_name, value
            )
        
        return value
    
    @staticmethod
    def validate_list(value: List, field_name: str,
                     min_items: int = 0,
                     max_items: int = 100,
                     item_type: type = None) -> List:
        """验证列表
        
        Args:
            value: 列表值
            field_name: 字段名称
            min_items: 最小项数
            max_items: 最大项数
            item_type: 项类型
            
        Returns:
            验证后的列表
            
        Raises:
            ValidationError: 验证失败
        """
        if value is None:
            raise ValidationError(f"{field_name}不能为空", field_name, value)
        
        if not isinstance(value, list):
            raise ValidationError(f"{field_name}必须是列表", field_name, value)
        
        if len(value) < min_items:
            raise ValidationError(
                f"{field_name}不能少于{min_items}项", 
                field_name, value
            )
        
        if len(value) > max_items:
            raise ValidationError(
                f"{field_name}不能多于{max_items}项", 
                field_name, value
            )
        
        if item_type:
            for i, item in enumerate(value):
                if not isinstance(item, item_type):
                    raise ValidationError(
                        f"{field_name}[{i}]必须是{item_type.__name__}类型",
                        field_name, value
                    )
        
        return value
    
    @staticmethod
    def validate_dict(value: Dict, field_name: str,
                     required_keys: List[str] = None) -> Dict:
        """验证字典
        
        Args:
            value: 字典值
            field_name: 字段名称
            required_keys: 必需键列表
            
        Returns:
            验证后的字典
            
        Raises:
            ValidationError: 验证失败
        """
        if value is None:
            raise ValidationError(f"{field_name}不能为空", field_name, value)
        
        if not isinstance(value, dict):
            raise ValidationError(f"{field_name}必须是字典", field_name, value)
        
        if required_keys:
            for key in required_keys:
                if key not in value:
                    raise ValidationError(
                        f"{field_name}缺少必需键: {key}",
                        field_name, value
                    )
        
        return value
    
    @staticmethod
    def validate_model_type(value: str) -> ModelType:
        """验证模型类型
        
        Args:
            value: 模型类型字符串
            
        Returns:
            模型类型枚举
            
        Raises:
            ValidationError: 验证失败
        """
        try:
            return ModelType(value.lower())
        except ValueError:
            valid_types = [t.value for t in ModelType]
            raise ValidationError(
                f"无效的模型类型: {value}，有效类型: {', '.join(valid_types)}",
                "model_type", value
            )
    
    @staticmethod
    def validate_prompt(prompt: Union[str, List[str]]) -> Union[str, List[str]]:
        """验证提示词
        
        Args:
            prompt: 提示词或提示词列表
            
        Returns:
            验证后的提示词
            
        Raises:
            ValidationError: 验证失败
        """
        if isinstance(prompt, str):
            return Validator.validate_string(
                prompt, "prompt", 
                min_length=1, 
                max_length=100000,
                allow_empty=False
            )
        elif isinstance(prompt, list):
            return Validator.validate_list(
                prompt, "prompt",
                min_items=1,
                max_items=100,
                item_type=str
            )
        else:
            raise ValidationError(
                "prompt必须是字符串或字符串列表",
                "prompt", prompt
            )
    
    @staticmethod
    def validate_generation_parameters(
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 50,
        frequency_penalty: float = 0.0,
        presence_penalty: float = 0.0,
        repetition_penalty: float = 1.0,
        max_tokens: int = 512
    ) -> Dict[str, Any]:
        """验证生成参数
        
        Args:
            temperature: 温度
            top_p: Top-p采样
            top_k: Top-k采样
            frequency_penalty: 频率惩罚
            presence_penalty: 存在惩罚
            repetition_penalty: 重复惩罚
            max_tokens: 最大token数
            
        Returns:
            验证后的参数字典
        """
        try:
            temperature = Validator.validate_float(
                temperature, "temperature", 0.0, 2.0
            )
            top_p = Validator.validate_float(top_p, "top_p", 0.0, 1.0)
            top_k = Validator.validate_integer(top_k, "top_k", 0, 1000)
            frequency_penalty = Validator.validate_float(
                frequency_penalty, "frequency_penalty", -2.0, 2.0
            )
            presence_penalty = Validator.validate_float(
                presence_penalty, "presence_penalty", -2.0, 2.0
            )
            repetition_penalty = Validator.validate_float(
                repetition_penalty, "repetition_penalty", 0.01, 2.0
            )
            max_tokens = Validator.validate_integer(
                max_tokens, "max_tokens", 1, 100000
            )
            
            return {
                'temperature': temperature,
                'top_p': top_p,
                'top_k': top_k,
                'frequency_penalty': frequency_penalty,
                'presence_penalty': presence_penalty,
                'repetition_penalty': repetition_penalty,
                'max_tokens': max_tokens
            }
            
        except ValidationError as e:
            raise ValidationError(f"生成参数验证失败: {e.message}", e.field, e.value)
    
    @staticmethod
    def validate_model_config(config: Dict[str, Any]) -> Dict[str, Any]:
        """验证模型配置
        
        Args:
            config: 模型配置字典
            
        Returns:
            验证后的配置字典
        """
        try:
            validated = {}
            
            # 验证必需字段
            if 'model_path' not in config:
                raise ValidationError("model_path是必需字段", "model_path")
            
            validated['model_path'] = Validator.validate_string(
                config['model_path'], "model_path", min_length=1
            )
            
            # 验证可选字段
            if 'model_type' in config:
                validated['model_type'] = Validator.validate_model_type(
                    config['model_type']
                ).value
            
            if 'max_model_len' in config:
                validated['max_model_len'] = Validator.validate_integer(
                    config['max_model_len'], "max_model_len", 1, 1000000
                )
            
            if 'tensor_parallel_size' in config:
                validated['tensor_parallel_size'] = Validator.validate_integer(
                    config['tensor_parallel_size'], "tensor_parallel_size", 1, 8
                )
            
            if 'gpu_memory_utilization' in config:
                validated['gpu_memory_utilization'] = Validator.validate_float(
                    config['gpu_memory_utilization'], "gpu_memory_utilization", 0.1, 1.0
                )
            
            if 'dtype' in config:
                dtype = config['dtype']
                valid_dtypes = ['auto', 'float16', 'bfloat16', 'float32']
                if dtype not in valid_dtypes:
                    raise ValidationError(
                        f"无效的dtype: {dtype}，有效值: {', '.join(valid_dtypes)}",
                        "dtype", dtype
                    )
                validated['dtype'] = dtype
            
            return validated
            
        except ValidationError as e:
            raise ValidationError(f"模型配置验证失败: {e.message}", e.field, e.value)
    
    @staticmethod
    def validate_chat_messages(messages: List[Dict[str, str]]) -> List[Dict[str, str]]:
        """验证聊天消息
        
        Args:
            messages: 消息列表
            
        Returns:
            验证后的消息列表
            
        Raises:
            ValidationError: 验证失败
        """
        try:
            messages = Validator.validate_list(
                messages, "messages", min_items=1, max_items=100
            )
            
            for i, message in enumerate(messages):
                # 验证消息结构
                message = Validator.validate_dict(
                    message, f"messages[{i}]", 
                    required_keys=['role', 'content']
                )
                
                # 验证角色
                role = Validator.validate_string(
                    message['role'], f"messages[{i}].role"
                )
                if role not in ['system', 'user', 'assistant']:
                    raise ValidationError(
                        f"无效的角色: {role}，有效值: system, user, assistant",
                        f"messages[{i}].role", role
                    )
                
                # 验证内容
                Validator.validate_string(
                    message['content'], f"messages[{i}].content",
                    min_length=1, max_length=100000
                )
            
            return messages
            
        except ValidationError as e:
            raise ValidationError(f"聊天消息验证失败: {e.message}", e.field, e.value)


def validate_api_request(request_data: Dict[str, Any]) -> Dict[str, Any]:
    """验证API请求
    
    Args:
        request_data: 请求数据
        
    Returns:
        验证后的请求数据
        
    Raises:
        ValidationError: 验证失败
    """
    validator = Validator()
    
    try:
        # 检查必需字段
        if 'prompt' not in request_data and 'messages' not in request_data:
            raise ValidationError("必须提供prompt或messages字段")
        
        validated = {}
        
        # 验证提示词
        if 'prompt' in request_data:
            validated['prompt'] = validator.validate_prompt(request_data['prompt'])
        
        # 验证聊天消息
        if 'messages' in request_data:
            validated['messages'] = validator.validate_chat_messages(request_data['messages'])
        
        # 验证生成参数
        generation_params = validator.validate_generation_parameters(
            temperature=request_data.get('temperature', 0.7),
            top_p=request_data.get('top_p', 0.9),
            top_k=request_data.get('top_k', 50),
            frequency_penalty=request_data.get('frequency_penalty', 0.0),
            presence_penalty=request_data.get('presence_penalty', 0.0),
            repetition_penalty=request_data.get('repetition_penalty', 1.0),
            max_tokens=request_data.get('max_tokens', 512)
        )
        validated.update(generation_params)
        
        # 验证其他可选字段
        if 'stop' in request_data:
            validated['stop'] = validator.validate_list(
                request_data['stop'], "stop", 
                min_items=0, max_items=10, 
                item_type=str
            )
        
        if 'logprobs' in request_data:
            validated['logprobs'] = validator.validate_integer(
                request_data['logprobs'], "logprobs", 0, 100
            )
        
        if 'echo' in request_data:
            if not isinstance(request_data['echo'], bool):
                raise ValidationError("echo必须是布尔值", "echo", request_data['echo'])
            validated['echo'] = request_data['echo']
        
        if 'stream' in request_data:
            if not isinstance(request_data['stream'], bool):
                raise ValidationError("stream必须是布尔值", "stream", request_data['stream'])
            validated['stream'] = request_data['stream']
        
        return validated
        
    except ValidationError as e:
        raise e


if __name__ == '__main__':
    # 测试验证器
    validator = Validator()
    
    # 测试字符串验证
    try:
        result = validator.validate_string("测试", "test_field")
        print(f"字符串验证通过: {result}")
    except ValidationError as e:
        print(f"字符串验证失败: {e}")
    
    # 测试整数验证
    try:
        result = validator.validate_integer(100, "test_int", max_value=200)
        print(f"整数验证通过: {result}")
    except ValidationError as e:
        print(f"整数验证失败: {e}")
    
    # 测试模型类型验证
    try:
        result = validator.validate_model_type("qwen")
        print(f"模型类型验证通过: {result}")
    except ValidationError as e:
        print(f"模型类型验证失败: {e}")
    
    # 测试API请求验证
    try:
        request = {
            "prompt": "测试提示词",
            "temperature": 0.8,
            "max_tokens": 100
        }
        result = validate_api_request(request)
        print(f"API请求验证通过: {result}")
    except ValidationError as e:
        print(f"API请求验证失败: {e}")