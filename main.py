#!/usr/bin/env python3
"""
VLLM Qwen推理服务主程序
"""
import argparse
import asyncio
import sys
import os

# 添加src目录到Python路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.config import Config
from src.models.vllm_engine import VLLMEngine
from src.api.server import APIServer
from src.utils.logger import setup_logger

logger = setup_logger(__name__)


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='VLLM Qwen推理服务')
    
    # 模型相关参数
    parser.add_argument('--model', type=str, required=True,
                       help='模型路径 (HuggingFace模型ID或本地路径)')
    parser.add_argument('--model-type', type=str, default='qwen',
                       choices=['qwen', 'qwen2', 'qwen-vl', 'custom'],
                       help='模型类型')
    
    # 服务相关参数
    parser.add_argument('--api', action='store_true',
                       help='启动API服务')
    parser.add_argument('--api-port', type=int, default=8000,
                       help='API服务端口')
    parser.add_argument('--api-host', type=str, default='0.0.0.0',
                       help='API服务主机地址')
    
    # 推理相关参数
    parser.add_argument('--max-model-len', type=int, default=4096,
                       help='最大模型长度')
    parser.add_argument('--tensor-parallel-size', type=int, default=1,
                       help='Tensor并行度')
    parser.add_argument('--gpu-memory-utilization', type=float, default=0.9,
                       help='GPU内存利用率 (0-1)')
    parser.add_argument('--dtype', type=str, default='auto',
                       choices=['auto', 'float16', 'bfloat16', 'float32'],
                       help='数据类型')
    
    # 其他参数
    parser.add_argument('--log-level', type=str, default='INFO',
                       choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
                       help='日志级别')
    parser.add_argument('--config', type=str, default=None,
                       help='配置文件路径')
    
    return parser.parse_args()


def main():
    """主函数"""
    args = parse_args()
    
    # 设置日志级别
    logger.setLevel(args.log_level)
    
    # 加载配置
    if args.config and os.path.exists(args.config):
        config = Config.from_file(args.config)
    else:
        config = Config()
    
    # 更新配置参数
    config.model_path = args.model
    config.model_type = args.model_type
    config.max_model_len = args.max_model_len
    config.tensor_parallel_size = args.tensor_parallel_size
    config.gpu_memory_utilization = args.gpu_memory_utilization
    config.dtype = args.dtype
    
    logger.info(f"配置加载完成: {config}")
    logger.info(f"模型路径: {args.model}")
    logger.info(f"模型类型: {args.model_type}")
    
    try:
        # 初始化VLLM引擎
        engine = VLLMEngine(config)
        engine.load_model()
        
        if args.api:
            # 启动API服务
            logger.info(f"启动API服务: {args.api_host}:{args.api_port}")
            server = APIServer(engine, config)
            server.run(host=args.api_host, port=args.api_port)
        else:
            # 交互式模式
            logger.info("进入交互式模式 (输入 'quit' 或 'exit' 退出)")
            while True:
                try:
                    prompt = input("\n>>> ")
                    if prompt.lower() in ['quit', 'exit', '退出']:
                        break
                    
                    if prompt.strip():
                        response = engine.generate(prompt)
                        print(f"\n{response}")
                        
                except KeyboardInterrupt:
                    print("\n\n收到中断信号，正在退出...")
                    break
                except Exception as e:
                    logger.error(f"推理错误: {e}")
                    
    except Exception as e:
        logger.error(f"启动失败: {e}")
        sys.exit(1)
    finally:
        if 'engine' in locals():
            engine.unload_model()
        logger.info("服务已停止")


if __name__ == '__main__':
    main()