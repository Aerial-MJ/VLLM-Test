#!/usr/bin/env python3
"""
模型下载脚本
"""
import os
import sys
import argparse
from pathlib import Path

# 添加src目录到Python路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from transformers import AutoModelForCausalLM, AutoTokenizer
from utils.logger import setup_logger

logger = setup_logger(__name__)


def download_model(model_name: str, output_dir: str, revision: str = None):
    """下载模型
    
    Args:
        model_name: 模型名称 (HuggingFace模型ID)
        output_dir: 输出目录
        revision: 模型版本
    """
    try:
        # 创建输出目录
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"开始下载模型: {model_name}")
        logger.info(f"输出目录: {output_path}")
        
        # 下载tokenizer
        logger.info("下载tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True,
            revision=revision
        )
        tokenizer.save_pretrained(output_path)
        logger.info("tokenizer下载完成")
        
        # 下载模型配置
        logger.info("下载模型配置...")
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            trust_remote_code=True,
            revision=revision,
            device_map="auto",  # 自动分配设备
            torch_dtype="auto"  # 自动选择数据类型
        )
        model.save_pretrained(output_path)
        logger.info("模型配置下载完成")
        
        logger.info(f"模型下载完成: {output_path}")
        
        # 检查文件
        required_files = ['config.json', 'tokenizer.json', 'model.safetensors']
        existing_files = [f.name for f in output_path.iterdir()]
        
        logger.info("文件检查:")
        for file in required_files:
            if file in existing_files:
                logger.info(f"  ✓ {file}")
            else:
                # 检查变体
                found = any(f.startswith(file.replace('.safetensors', '-')) for f in existing_files)
                if found:
                    logger.info(f"  ✓ {file} (变体)")
                else:
                    logger.warning(f"  ✗ {file}")
        
        return True
        
    except Exception as e:
        logger.error(f"模型下载失败: {e}")
        return False


def list_available_models():
    """列出可用的Qwen模型"""
    models = [
        {
            "name": "Qwen2.5-7B-Instruct",
            "id": "Qwen/Qwen2.5-7B-Instruct",
            "description": "Qwen2.5 7B指令微调版本",
            "size": "~14GB"
        },
        {
            "name": "Qwen2.5-14B-Instruct",
            "id": "Qwen/Qwen2.5-14B-Instruct",
            "description": "Qwen2.5 14B指令微调版本",
            "size": "~28GB"
        },
        {
            "name": "Qwen2-7B-Instruct",
            "id": "Qwen/Qwen2-7B-Instruct",
            "description": "Qwen2 7B指令微调版本",
            "size": "~14GB"
        },
        {
            "name": "Qwen2-14B-Instruct",
            "id": "Qwen/Qwen2-14B-Instruct",
            "description": "Qwen2 14B指令微调版本",
            "size": "~28GB"
        },
        {
            "name": "Qwen-7B-Chat",
            "id": "Qwen/Qwen-7B-Chat",
            "description": "Qwen 7B聊天版本",
            "size": "~14GB"
        },
        {
            "name": "Qwen-14B-Chat",
            "id": "Qwen/Qwen-14B-Chat",
            "description": "Qwen 14B聊天版本",
            "size": "~28GB"
        },
        {
            "name": "Qwen1.5-7B-Chat",
            "id": "Qwen/Qwen1.5-7B-Chat",
            "description": "Qwen1.5 7B聊天版本",
            "size": "~14GB"
        },
        {
            "name": "Qwen1.5-14B-Chat",
            "id": "Qwen/Qwen1.5-14B-Chat",
            "description": "Qwen1.5 14B聊天版本",
            "size": "~28GB"
        },
    ]
    
    print("\n可用的Qwen模型:")
    print("=" * 80)
    for model in models:
        print(f"名称: {model['name']}")
        print(f"ID: {model['id']}")
        print(f"描述: {model['description']}")
        print(f"大小: {model['size']}")
        print("-" * 80)


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='模型下载工具')
    parser.add_argument('--model', type=str, help='模型名称或ID')
    parser.add_argument('--output', type=str, default='models', help='输出目录')
    parser.add_argument('--revision', type=str, help='模型版本')
    parser.add_argument('--list', action='store_true', help='列出可用模型')
    
    args = parser.parse_args()
    
    if args.list:
        list_available_models()
        return
    
    if not args.model:
        print("错误: 请使用 --model 参数指定要下载的模型")
        print("示例: python download_model.py --model Qwen/Qwen-7B-Chat")
        print("使用 --list 查看可用模型列表")
        return
    
    success = download_model(args.model, args.output, args.revision)
    
    if success:
        print(f"\n模型下载成功!")
        print(f"请更新配置文件中的 model_path 为: {args.output}")
    else:
        print("\n模型下载失败!")
        sys.exit(1)


if __name__ == '__main__':
    main()