#!/usr/bin/env python3
"""
客户端使用示例
"""
import requests
import json
import time
from typing import List, Dict, Any


class VLLMClient:
    """VLLM API客户端"""
    
    def __init__(self, base_url: str = "http://localhost:8000"):
        """初始化客户端
        
        Args:
            base_url: API服务器地址
        """
        self.base_url = base_url
        self.api_prefix = f"{base_url}/v1"
    
    def health_check(self) -> bool:
        """健康检查
        
        Returns:
            服务是否健康
        """
        try:
            response = requests.get(f"{self.base_url}/health")
            if response.status_code == 200:
                data = response.json()
                return data.get('status') == 'healthy'
            return False
        except:
            return False
    
    def get_model_info(self) -> Dict[str, Any]:
        """获取模型信息
        
        Returns:
            模型信息
        """
        response = requests.get(f"{self.api_prefix}/models")
        response.raise_for_status()
        return response.json()
    
    def completion(self, prompt: str, **kwargs) -> Dict[str, Any]:
        """文本补全
        
        Args:
            prompt: 提示词
            **kwargs: 其他参数
            
        Returns:
            补全结果
        """
        payload = {
            "prompt": prompt,
            **kwargs
        }
        
        response = requests.post(f"{self.api_prefix}/completions", json=payload)
        response.raise_for_status()
        return response.json()
    
    def chat_completion(self, messages: List[Dict[str, str]], **kwargs) -> Dict[str, Any]:
        """聊天补全
        
        Args:
            messages: 消息列表
            **kwargs: 其他参数
            
        Returns:
            聊天结果
        """
        payload = {
            "messages": messages,
            **kwargs
        }
        
        response = requests.post(f"{self.api_prefix}/chat/completions", json=payload)
        response.raise_for_status()
        return response.json()
    
    def stream_completion(self, prompt: str, **kwargs):
        """流式文本补全
        
        Args:
            prompt: 提示词
            **kwargs: 其他参数
            
        Yields:
            流式响应块
        """
        payload = {
            "prompt": prompt,
            "stream": True,
            **kwargs
        }
        
        response = requests.post(f"{self.api_prefix}/completions/stream", 
                                json=payload, stream=True)
        response.raise_for_status()
        
        for line in response.iter_lines():
            if line:
                line_str = line.decode('utf-8')
                if line_str.startswith('data: '):
                    data_str = line_str[6:]
                    if data_str == '[DONE]':
                        break
                    
                    try:
                        data = json.loads(data_str)
                        yield data
                    except json.JSONDecodeError:
                        continue
    
    def batch_completion(self, prompts: List[str], **kwargs) -> Dict[str, Any]:
        """批量补全
        
        Args:
            prompts: 提示词列表
            **kwargs: 其他参数
            
        Returns:
            批量结果
        """
        payload = {
            "prompt": prompts,
            **kwargs
        }
        
        response = requests.post(f"{self.api_prefix}/completions", json=payload)
        response.raise_for_status()
        return response.json()
    
    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息
        
        Returns:
            统计信息
        """
        response = requests.get(f"{self.api_prefix}/stats")
        response.raise_for_status()
        return response.json()
    
    def reset_stats(self) -> bool:
        """重置统计信息
        
        Returns:
            是否成功
        """
        response = requests.post(f"{self.api_prefix}/stats/reset")
        return response.status_code == 200


def example_simple_completion():
    """简单补全示例"""
    print("简单补全示例")
    print("=" * 60)
    
    client = VLLMClient()
    
    # 健康检查
    if not client.health_check():
        print("服务不可用")
        return
    
    # 获取模型信息
    model_info = client.get_model_info()
    print(f"模型: {model_info.get('model_type', '未知')}")
    print(f"状态: {model_info.get('status', '未知')}")
    
    # 文本补全
    result = client.completion(
        prompt="人工智能是",
        max_tokens=50,
        temperature=0.7
    )
    
    print(f"\n补全结果: {result['choices'][0]['text']}")
    print(f"使用统计: {result['usage']}")


def example_chat_conversation():
    """聊天对话示例"""
    print("\n聊天对话示例")
    print("=" * 60)
    
    client = VLLMClient()
    
    # 多轮对话
    conversation = [
        {"role": "system", "content": "你是一个AI助手，回答要简洁明了"},
        {"role": "user", "content": "什么是机器学习？"}
    ]
    
    print(f"用户: {conversation[-1]['content']}")
    
    # 第一轮
    result = client.chat_completion(
        messages=conversation,
        max_tokens=100,
        temperature=0.8
    )
    
    response = result['choices'][0]['message']['content']
    print(f"AI: {response}")
    
    # 添加AI回复到对话历史
    conversation.append({"role": "assistant", "content": response})
    
    # 第二轮
    conversation.append({"role": "user", "content": "机器学习和深度学习的区别是什么？"})
    print(f"\n用户: {conversation[-1]['content']}")
    
    result = client.chat_completion(
        messages=conversation,
        max_tokens=150,
        temperature=0.8
    )
    
    response = result['choices'][0]['message']['content']
    print(f"AI: {response}")


def example_streaming():
    """流式输出示例"""
    print("\n流式输出示例")
    print("=" * 60)
    
    client = VLLMClient()
    
    print("开始流式生成 (按Ctrl+C停止)...")
    print("问题: 请详细解释一下Transformer模型")
    
    full_response = ""
    
    try:
        for chunk in client.stream_completion(
            prompt="请详细解释一下Transformer模型",
            max_tokens=200,
            temperature=0.7
        ):
            if 'choices' in chunk:
                text = chunk['choices'][0]['text']
                print(text, end='', flush=True)
                full_response += text
        
        print(f"\n\n完整响应长度: {len(full_response)}字符")
        
    except KeyboardInterrupt:
        print("\n\n用户中断")
    except Exception as e:
        print(f"\n流式生成出错: {e}")


def example_batch_processing():
    """批量处理示例"""
    print("\n批量处理示例")
    print("=" * 60)
    
    client = VLLMClient()
    
    # 批量问题
    questions = [
        "中国的首都是？",
        "法国的首都是？",
        "日本的首都是？",
        "美国的首都是？",
        "英国的首都是？"
    ]
    
    print(f"批量处理 {len(questions)} 个问题")
    
    result = client.batch_completion(
        prompts=questions,
        max_tokens=10,
        temperature=0.7
    )
    
    for i, choice in enumerate(result['choices']):
        print(f"问题 {i+1}: {questions[i]}")
        print(f"回答 {i+1}: {choice['text'].strip()}")
        print()


def example_performance_monitoring():
    """性能监控示例"""
    print("\n性能监控示例")
    print("=" * 60)
    
    client = VLLMClient()
    
    # 重置统计
    client.reset_stats()
    print("统计信息已重置")
    
    # 执行一些请求
    print("执行性能测试...")
    start_time = time.time()
    
    requests_count = 10
    for i in range(requests_count):
        client.completion(
            prompt=f"测试请求 {i+1}",
            max_tokens=20
        )
        print(f"完成请求 {i+1}/{requests_count}")
    
    elapsed = time.time() - start_time
    
    # 获取统计
    stats = client.get_stats()
    
    print(f"\n性能统计:")
    print(f"  总请求数: {stats['total_requests']}")
    print(f"  总token数: {stats['total_tokens']}")
    print(f"  总时间: {elapsed:.2f}s")
    print(f"  平均延迟: {stats['avg_latency']:.3f}s")
    print(f"  TPS: {stats['tps']:.2f} tokens/s")
    print(f"  RPS: {stats['rps']:.2f} requests/s")


def example_error_handling():
    """错误处理示例"""
    print("\n错误处理示例")
    print("=" * 60)
    
    client = VLLMClient("http://localhost:9999")  # 错误的地址
    
    try:
        client.health_check()
    except requests.exceptions.ConnectionError as e:
        print(f"连接错误（预期）: {e}")
    
    # 使用正确的地址
    client = VLLMClient()
    
    try:
        # 无效的参数
        result = client.completion(
            prompt="",
            max_tokens=-10
        )
    except requests.exceptions.HTTPError as e:
        print(f"HTTP错误（预期）: {e.response.status_code}")
        print(f"错误信息: {e.response.text}")


def example_advanced_usage():
    """高级使用示例"""
    print("\n高级使用示例")
    print("=" * 60)
    
    client = VLLMClient()
    
    # 使用高级参数
    result = client.completion(
        prompt="生成一段创意故事开头",
        max_tokens=100,
        temperature=1.2,  # 更高的创造性
        top_p=0.95,
        frequency_penalty=0.5,  # 减少重复
        presence_penalty=0.3,   # 鼓励新话题
        stop=["。", "！", "？"]  # 中文标点停止词
    )
    
    print(f"创意故事: {result['choices'][0]['text']}")
    
    # 带logprobs的请求
    result = client.completion(
        prompt="填空：北京是中国的__",
        max_tokens=5,
        logprobs=5  # 返回top 5 logprobs
    )
    
    print(f"\n填空结果: {result['choices'][0]['text']}")
    if 'logprobs' in result['choices'][0]:
        print("Top 5 logprobs:")
        for token, logprob in zip(result['choices'][0].get('tokens', []),
                                 result['choices'][0]['logprobs']):
            print(f"  '{token}': {logprob}")


def main():
    """主函数"""
    print("VLLM API客户端使用示例")
    print("=" * 60)
    
    # 检查服务是否可用
    client = VLLMClient()
    
    print("检查服务状态...")
    if not client.health_check():
        print("错误: VLLM服务不可用")
        print("请确保:")
        print("1. 服务已启动: python main.py --model <模型路径> --api")
        print("2. 服务地址正确")
        return
    
    print("服务正常，开始示例...")
    
    try:
        example_simple_completion()
        example_chat_conversation()
        example_batch_processing()
        example_performance_monitoring()
        example_error_handling()
        example_advanced_usage()
        
        # 流式示例需要用户交互，放在最后
        try:
            example_streaming()
        except KeyboardInterrupt:
            print("\n流式示例被用户中断")
        
        print("\n" + "=" * 60)
        print("所有示例完成!")
        print("=" * 60)
        
    except Exception as e:
        print(f"\n示例执行出错: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()