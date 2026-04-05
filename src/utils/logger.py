"""
日志工具
"""
import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path
import os


def setup_logger(name: str = None, log_level: str = "INFO") -> logging.Logger:
    """设置日志记录器
    
    Args:
        name: 日志记录器名称
        log_level: 日志级别 (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        
    Returns:
        配置好的日志记录器
    """
    logger = logging.getLogger(name)
    
    # 避免重复添加handler
    if logger.handlers:
        return logger
    
    # 设置日志级别
    level = getattr(logging, log_level.upper(), logging.INFO)
    logger.setLevel(level)
    
    # 创建格式化器
    formatter = logging.Formatter(
        fmt='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # 控制台handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # 文件handler
    try:
        # 确保日志目录存在
        log_dir = Path("logs")
        log_dir.mkdir(exist_ok=True)
        
        # 创建轮转文件handler
        file_handler = RotatingFileHandler(
            log_dir / "vllm_service.log",
            maxBytes=10 * 1024 * 1024,  # 10MB
            backupCount=5,
            encoding='utf-8'
        )
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    except Exception as e:
        logger.warning(f"无法创建文件日志handler: {e}")
    
    # 避免日志传播到根记录器
    logger.propagate = False
    
    return logger


def get_logger(name: str = None) -> logging.Logger:
    """获取日志记录器
    
    Args:
        name: 日志记录器名称
        
    Returns:
        日志记录器
    """
    return logging.getLogger(name)


class LoggerMixin:
    """日志混入类"""
    
    @property
    def logger(self):
        """获取日志记录器"""
        if not hasattr(self, '_logger'):
            class_name = self.__class__.__name__
            self._logger = setup_logger(class_name)
        return self._logger


def log_execution_time(logger: logging.Logger = None):
    """记录函数执行时间的装饰器
    
    Args:
        logger: 日志记录器，如果为None则使用默认记录器
    """
    def decorator(func):
        def wrapper(*args, **kwargs):
            import time
            start_time = time.time()
            
            # 获取合适的日志记录器
            if logger is None:
                func_logger = setup_logger(func.__module__)
            else:
                func_logger = logger
            
            func_logger.debug(f"开始执行: {func.__name__}")
            
            try:
                result = func(*args, **kwargs)
                elapsed_time = time.time() - start_time
                func_logger.debug(f"执行完成: {func.__name__}, 耗时: {elapsed_time:.3f}秒")
                return result
            except Exception as e:
                elapsed_time = time.time() - start_time
                func_logger.error(f"执行失败: {func.__name__}, 耗时: {elapsed_time:.3f}秒, 错误: {e}")
                raise
        
        return wrapper
    return decorator


def setup_system_logger():
    """设置系统级日志记录器"""
    # 设置根记录器
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.WARNING)
    
    # 添加控制台handler
    console_handler = logging.StreamHandler(sys.stderr)
    console_handler.setLevel(logging.WARNING)
    console_formatter = logging.Formatter('%(levelname)s: %(message)s')
    console_handler.setFormatter(console_formatter)
    root_logger.addHandler(console_handler)


def set_log_level(logger_name: str, level: str):
    """设置指定日志记录器的级别
    
    Args:
        logger_name: 日志记录器名称
        level: 日志级别
    """
    logger = logging.getLogger(logger_name)
    log_level = getattr(logging, level.upper(), logging.INFO)
    logger.setLevel(log_level)
    
    # 更新所有handler的级别
    for handler in logger.handlers:
        handler.setLevel(log_level)


def create_file_logger(name: str, log_file: str, level: str = "INFO"):
    """创建文件日志记录器
    
    Args:
        name: 日志记录器名称
        log_file: 日志文件路径
        level: 日志级别
        
    Returns:
        日志记录器
    """
    logger = logging.getLogger(name)
    
    # 避免重复添加handler
    for handler in logger.handlers:
        if isinstance(handler, logging.FileHandler) and handler.baseFilename == os.path.abspath(log_file):
            return logger
    
    # 设置日志级别
    log_level = getattr(logging, level.upper(), logging.INFO)
    logger.setLevel(log_level)
    
    # 确保日志目录存在
    log_dir = Path(log_file).parent
    log_dir.mkdir(parents=True, exist_ok=True)
    
    # 创建文件handler
    file_handler = logging.FileHandler(log_file, encoding='utf-8')
    file_handler.setLevel(log_level)
    
    # 创建格式化器
    formatter = logging.Formatter(
        fmt='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    file_handler.setFormatter(formatter)
    
    logger.addHandler(file_handler)
    logger.propagate = False
    
    return logger


# 默认的系统日志记录器
system_logger = setup_logger("system")


if __name__ == '__main__':
    # 测试日志功能
    logger = setup_logger("test")
    logger.debug("调试信息")
    logger.info("一般信息")
    logger.warning("警告信息")
    logger.error("错误信息")
    
    # 测试执行时间装饰器
    @log_execution_time(logger)
    def test_function():
        import time
        time.sleep(0.1)
        return "测试完成"
    
    test_function()