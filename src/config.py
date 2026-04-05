"""
配置文件管理
"""
import os
import yaml
import json
from dataclasses import dataclass, field, asdict
from typing import Optional, Dict, Any, List
from pathlib import Path


@dataclass
class ModelConfig:
    """模型配置"""
    model_path: str = "Qwen/Qwen-7B-Chat"
    model_type: str = "qwen"
    trust_remote_code: bool = True
    revision: Optional[str] = None
    download_dir: Optional[str] = None
    
    # VLLM配置
    max_model_len: int = 4096
    tensor_parallel_size: int = 1
    gpu_memory_utilization: float = 0.9
    dtype: str = "auto"  # auto, float16, bfloat16, float32
    quantization: Optional[str] = None  # awq, gptq, None
    enforce_eager: bool = False
    max_context_len_to_capture: int = 8192
    
    # 推理配置
    max_tokens: int = 512
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 50
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0
    repetition_penalty: float = 1.0
    stop: List[str] = field(default_factory=list)
    logprobs: Optional[int] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return asdict(self)


@dataclass
class ServerConfig:
    """服务器配置"""
    host: str = "0.0.0.0"
    port: int = 8000
    workers: int = 1
    log_level: str = "info"
    reload: bool = False
    
    # API配置
    api_prefix: str = "/v1"
    cors_origins: List[str] = field(default_factory=lambda: ["*"])
    request_timeout: int = 300  # 5分钟
    max_request_size: int = 10485760  # 10MB
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return asdict(self)


@dataclass
class LoggingConfig:
    """日志配置"""
    level: str = "INFO"
    format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    file_path: Optional[str] = "logs/vllm_service.log"
    max_size: int = 10485760  # 10MB
    backup_count: int = 5
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return asdict(self)


@dataclass
class MonitoringConfig:
    """监控配置"""
    enabled: bool = True
    prometheus_port: int = 9090
    metrics_interval: int = 30  # 秒
    health_check_endpoint: str = "/health"
    
    # GPU监控
    gpu_monitoring: bool = True
    memory_threshold: float = 0.95  # GPU内存阈值
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return asdict(self)


class Config:
    """配置管理类"""
    
    def __init__(self, config_file: Optional[str] = None):
        """初始化配置
        
        Args:
            config_file: 配置文件路径
        """
        # 默认配置
        self.model = ModelConfig()
        self.server = ServerConfig()
        self.logging = LoggingConfig()
        self.monitoring = MonitoringConfig()
        
        # 从配置文件加载
        if config_file and os.path.exists(config_file):
            self.load(config_file)
    
    def load(self, config_file: str):
        """从配置文件加载配置
        
        Args:
            config_file: 配置文件路径
        """
        config_file = Path(config_file)
        
        if config_file.suffix in ['.yaml', '.yml']:
            self._load_yaml(config_file)
        elif config_file.suffix == '.json':
            self._load_json(config_file)
        else:
            raise ValueError(f"不支持的配置文件格式: {config_file.suffix}")
    
    def _load_yaml(self, config_file: Path):
        """从YAML文件加载配置"""
        with open(config_file, 'r', encoding='utf-8') as f:
            config_dict = yaml.safe_load(f)
        self._update_from_dict(config_dict)
    
    def _load_json(self, config_file: Path):
        """从JSON文件加载配置"""
        with open(config_file, 'r', encoding='utf-8') as f:
            config_dict = json.load(f)
        self._update_from_dict(config_dict)
    
    def _update_from_dict(self, config_dict: Dict[str, Any]):
        """从字典更新配置"""
        if 'model' in config_dict:
            for key, value in config_dict['model'].items():
                if hasattr(self.model, key):
                    setattr(self.model, key, value)
        
        if 'server' in config_dict:
            for key, value in config_dict['server'].items():
                if hasattr(self.server, key):
                    setattr(self.server, key, value)
        
        if 'logging' in config_dict:
            for key, value in config_dict['logging'].items():
                if hasattr(self.logging, key):
                    setattr(self.logging, key, value)
        
        if 'monitoring' in config_dict:
            for key, value in config_dict['monitoring'].items():
                if hasattr(self.monitoring, key):
                    setattr(self.monitoring, key, value)
    
    def save(self, config_file: str):
        """保存配置到文件
        
        Args:
            config_file: 配置文件路径
        """
        config_file = Path(config_file)
        config_dict = self.to_dict()
        
        if config_file.suffix in ['.yaml', '.yml']:
            with open(config_file, 'w', encoding='utf-8') as f:
                yaml.dump(config_dict, f, default_flow_style=False, allow_unicode=True)
        elif config_file.suffix == '.json':
            with open(config_file, 'w', encoding='utf-8') as f:
                json.dump(config_dict, f, ensure_ascii=False, indent=2)
        else:
            raise ValueError(f"不支持的配置文件格式: {config_file.suffix}")
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            'model': self.model.to_dict(),
            'server': self.server.to_dict(),
            'logging': self.logging.to_dict(),
            'monitoring': self.monitoring.to_dict()
        }
    
    @classmethod
    def from_file(cls, config_file: str) -> 'Config':
        """从配置文件创建配置实例
        
        Args:
            config_file: 配置文件路径
            
        Returns:
            Config实例
        """
        return cls(config_file)
    
    def __str__(self) -> str:
        """字符串表示"""
        return f"Config(model={self.model.model_path}, server={self.server.host}:{self.server.port})"
    
    def __repr__(self) -> str:
        """表示"""
        return f"Config({self.to_dict()})"


# 默认配置实例
default_config = Config()


if __name__ == '__main__':
    # 创建默认配置文件
    config = Config()
    config.save('config.yaml')
    print("默认配置文件已创建: config.yaml")
    
    # 也可以保存为JSON
    config.save('config.json')
    print("默认配置文件已创建: config.json")