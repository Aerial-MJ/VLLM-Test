#!/usr/bin/env python3
"""
VLLM Qwen推理框架使用示例
"""
import sys
import os

# 添加src目录到Python路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from models.vllm_engine import VLLMEngine, GenerationRequest
from models.qwen_model import QwenModel
from config import Config


def example_basic_usage():
    """基本使用示例"""
    print("=" * 60)
    print("基本使用示例")
    print("=" * 60)
    
    # 1. 创建配置
    config = Config()
    config.model.model_path = "models/Qwen-7B-Chat"  # 修改为你的模型路径
    config.model.max_tokens = 100
    config.model.temperature = 0.7
    
    # 2. 创建引擎
    engine = VLLMEngine(config)
    
    # 3. 加载模型
    print("加载模型中...")
    engine.load_model()
    print("模型加载完成")
    
    # 4. 基本推理
    print("\n基本推理示例:")
    request = GenerationRequest(
        prompt="中国的首都是",
        max_tokens=20,
        temperature=0.7
    )
    
    response = engine.generate(request)
    print(f"问题: {request.prompt}")
    print(f"回答: {response.text}")
    print(f"使用统计: {response.metadata}")
    
    # 5. 获取模型信息
    print("\n模型信息:")
    model_info = engine.get_model_info()
    for key, value in model_info.items():
        print(f"  {key}: {value}")
    
    # 6. 卸载模型
    engine.unload_model()


def example_qwen_chat():
    """Qwen聊天示例"""
    print("\n" + "=" * 60)
    print("Qwen聊天示例")
    print("=" * 60)
    
    # 1. 创建配置
    config = Config()
    config.model.model_path = "models/Qwen-7B-Chat"
    config.model.model_type = "qwen"
    
    # 2. 创建Qwen模型
    qwen = QwenModel(config)
    
    # 3. 加载模型
    print("加载Qwen模型中...")
    qwen.load_model()
    print("模型加载完成")
    
    # 4. 聊天推理
    print("\n聊天推理示例:")
    
    messages = [
        {"role": "system", "content": "你是一个AI助手"},
        {"role": "user", "content": "你好，介绍一下你自己"}
    ]
    
    response = qwen.generate_chat(
        messages=messages,
        max_tokens=150,
        temperature=0.8
    )
    
    print(f"系统提示: {messages[0]['content']}")
    print(f"用户消息: {messages[1]['content']}")
    print(f"AI回复: {response.text}")
    
    # 5. 多轮对话
    print("\n多轮对话示例:")
    
    conversation = [
        {"role": "system", "content": "你是一个友好的AI助手"},
        {"role": "user", "content": "今天的天气怎么样？"},
        {"role": "assistant", "content": "我是一个AI，无法获取实时天气信息。但是我可以告诉你一些关于天气的一般知识。"},
        {"role": "user", "content": "那你能告诉我一些关于气候变化的科学事实吗？"}
    ]
    
    response = qwen.generate_chat(
        messages=conversation,
        max_tokens=200,
        temperature=0.7
    )
    
    print(f"AI回复: {response.text}")
    
    # 6. 卸载模型
    qwen.unload_model()


def example_batch_inference():
    """批量推理示例"""
    print("\n" + "=" * 60)
    print("批量推理示例")
    print("=" * 60)
    
    config = Config()
    config.model.model_path = "models/Qwen-7B-Chat"
    
    engine = VLLMEngine(config)
    
    print("加载模型中...")
    engine.load_model()
    print("模型加载完成")
    
    # 批量提示词
    prompts = [
        "中国的首都是",
        "法国的首都是",
        "日本的首都是",
        "美国的首都是"
    ]
    
    print(f"\n批量处理 {len(prompts)} 个提示词")
    
    # 创建批量请求
    request = GenerationRequest(
        prompt=prompts,
        max_tokens=10,
        temperature=0.7
    )
    
    responses = engine.generate(request)
    
    for i, response in enumerate(responses):
        print(f"问题 {i+1}: {prompts[i]}")
        print(f"回答 {i+1}: {response.text.strip()}")
        print(f"使用统计: {response.metadata}")
        print()
    
    # 获取统计信息
    stats = engine.get_stats()
    print("批量推理统计:")
    print(f"  总请求数: {stats['total_requests']}")
    print(f"  总token数: {stats['total_tokens']}")
    print(f"  平均延迟: {stats['avg_latency']:.3f}s")
    print(f"  TPS: {stats['tps']:.2f} tokens/s")
    
    engine.unload_model()


def example_custom_config():
    """自定义配置示例"""
    print("\n" + "=" * 60)
    print("自定义配置示例")
    print("=" * 60)
    
    # 从配置文件加载
    config = Config.from_file("config.yaml")
    
    # 自定义设置
    config.model.max_model_len = 8192  # 增加最大模型长度
    config.model.tensor_parallel_size = 2  # 使用2个GPU
    config.model.gpu_memory_utilization = 0.8  # 调整GPU内存使用
    config.model.dtype = "float16"  # 使用FP16
    
    # 自定义推理参数
    config.model.max_tokens = 1024
    config.model.temperature = 0.8
    config.model.top_p = 0.95
    
    print("自定义配置:")
    print(f"  最大模型长度: {config.model.max_model_len}")
    print(f"  Tensor并行度: {config.model.tensor_parallel_size}")
    print(f"  GPU内存利用率: {config.model.gpu_memory_utilization}")
    print(f"  数据类型: {config.model.dtype}")
    print(f"  最大token数: {config.model.max_tokens}")
    print(f"  温度: {config.model.temperature}")
    print(f"  Top-p: {config.model.top_p}")


def example_error_handling():
    """错误处理示例"""
    print("\n" + "=" * 60)
    print("错误处理示例")
    print("=" * 60)
    
    config = Config()
    config.model.model_path = "models/Qwen-7B-Chat"
    
    engine = VLLMEngine(config)
    
    try:
        # 尝试在未加载模型时推理
        request = GenerationRequest(prompt="测试")
        response = engine.generate(request)
    except RuntimeError as e:
        print(f"预期错误: {e}")
    
    try:
        # 加载模型
        engine.load_model()
        
        # 无效的请求参数
        request = GenerationRequest(
            prompt="",
            max_tokens=-10,  # 无效的值
            temperature=3.0  # 无效的值
        )
        
        if engine.validate_request(request):
            response = engine.generate(request)
        else:
            print("请求验证失败（预期）")
            
    except ValueError as e:
        print(f"参数验证错误: {e}")
    finally:
        if engine.llm:
            engine.unload_model()


def example_advanced_features():
    """高级功能示例"""
    print("\n" + "=" * 60)
    print("高级功能示例")
    print("=" * 60)
    
    config = Config()
    config.model.model_path = "models/Qwen-7B-Chat"
    
    engine = VLLMEngine(config)
    
    print("加载模型中...")
    engine.load_model()
    
    # 使用上下文管理器
    print("\n使用上下文管理器:")
    with engine.inference_context():
        request = GenerationRequest(
            prompt="什么是机器学习？",
            max_tokens=100,
            temperature=0.7
        )
        response = engine.generate(request)
        print(f"回答: {response.text[:100]}...")
    
    # 重新加载后的状态
    print(f"\n引擎状态: {'已加载' if engine.llm else '未加载'}")
    
    # 重置统计信息
    engine.reset_stats()
    print("统计信息已重置")
    
    # 连续推理
    print("\n连续推理示例:")
    prompts = [
        "第一句话",
        "第二句话",
        "第三句话"
    ]
    
    for i, prompt in enumerate(prompts):
        request = GenerationRequest(
            prompt=prompt,
            max_tokens=20
        )
        response = engine.generate(request)
        print(f"推理 {i+1}: {response.text[:50]}...")
    
    # 查看统计
    stats = engine.get_stats()
    print(f"\n最终统计:")
    print(f"  总推理次数: {stats['total_requests']}")
    print(f"  总处理时间: {stats['total_time']:.2f}s")
    print(f"  平均延迟: {stats['avg_latency']:.3f}s")
    
    engine.unload_model()


def main():
    """主函数"""
    print("VLLM Qwen推理框架使用示例")
    print("=" * 60)
    
    # 注意：这些示例假设模型已经下载到 models/Qwen-7B-Chat 目录
    # 如果模型不存在，某些示例会失败
    
    try:
        example_basic_usage()
        example_qwen_chat()
        example_batch_inference()
        example_custom_config()
        example_error_handling()
        example_advanced_features()
        
        print("\n" + "=" * 60)
        print("所有示例完成!")
        print("=" * 60)
        
    except Exception as e:
        print(f"\n示例执行出错: {e}")
        print("请确保:")
        print("1. 模型已下载到 models/Qwen-7B-Chat 目录")
        print("2. 依赖已安装: pip install -r requirements.txt")
        print("3. 有足够的GPU内存")


if __name__ == '__main__':
    main()