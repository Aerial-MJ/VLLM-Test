#!/usr/bin/env python3
"""
API测试脚本
"""
import requests
import json
import time
import sys
from typing import Dict, Any, List


def test_health(base_url: str = "http://localhost:8000"):
    """测试健康检查"""
    print("测试健康检查...")
    try:
        response = requests.get(f"{base_url}/health")
        print(f"状态码: {response.status_code}")
        print(f"响应: {response.json()}")
        return response.status_code == 200
    except Exception as e:
        print(f"健康检查失败: {e}")
        return False


def test_model_info(base_url: str = "http://localhost:8000"):
    """测试模型信息"""
    print("\n测试模型信息...")
    try:
        response = requests.get(f"{base_url}/v1/models")
        print(f"状态码: {response.status_code}")
        print(f"响应: {json.dumps(response.json(), indent=2, ensure_ascii=False)}")
        return response.status_code == 200
    except Exception as e:
        print(f"模型信息获取失败: {e}")
        return False


def test_completion(base_url: str = "http://localhost:8000"):
    """测试文本补全"""
    print("\n测试文本补全...")
    
    payload = {
        "prompt": "中国的首都是",
        "max_tokens": 20,
        "temperature": 0.7,
        "top_p": 0.9
    }
    
    try:
        start_time = time.time()
        response = requests.post(f"{base_url}/v1/completions", json=payload)
        elapsed = time.time() - start_time
        
        print(f"状态码: {response.status_code}")
        print(f"响应时间: {elapsed:.3f}秒")
        
        if response.status_code == 200:
            data = response.json()
            print(f"补全结果: {data['choices'][0]['text']}")
            print(f"使用统计: {data['usage']}")
            return True
        else:
            print(f"错误: {response.text}")
            return False
            
    except Exception as e:
        print(f"文本补全失败: {e}")
        return False


def test_chat_completion(base_url: str = "http://localhost:8000"):
    """测试聊天补全"""
    print("\n测试聊天补全...")
    
    payload = {
        "messages": [
            {"role": "system", "content": "你是一个AI助手"},
            {"role": "user", "content": "你好，介绍一下你自己"}
        ],
        "max_tokens": 100,
        "temperature": 0.8
    }
    
    try:
        start_time = time.time()
        response = requests.post(f"{base_url}/v1/chat/completions", json=payload)
        elapsed = time.time() - start_time
        
        print(f"状态码: {response.status_code}")
        print(f"响应时间: {elapsed:.3f}秒")
        
        if response.status_code == 200:
            data = response.json()
            message = data['choices'][0]['message']
            print(f"角色: {message['role']}")
            print(f"内容: {message['content']}")
            print(f"使用统计: {data['usage']}")
            return True
        else:
            print(f"错误: {response.text}")
            return False
            
    except Exception as e:
        print(f"聊天补全失败: {e}")
        return False


def test_stream_completion(base_url: str = "http://localhost:8000"):
    """测试流式文本补全"""
    print("\n测试流式文本补全...")
    
    payload = {
        "prompt": "人工智能是",
        "max_tokens": 50,
        "temperature": 0.7,
        "stream": True
    }
    
    try:
        print("开始流式响应 (按Ctrl+C停止)...")
        response = requests.post(f"{base_url}/v1/completions/stream", json=payload, stream=True)
        
        if response.status_code == 200:
            for line in response.iter_lines():
                if line:
                    line_str = line.decode('utf-8')
                    if line_str.startswith('data: '):
                        data_str = line_str[6:]
                        if data_str == '[DONE]':
                            print("\n流式响应结束")
                            break
                        
                        try:
                            data = json.loads(data_str)
                            if 'choices' in data:
                                text = data['choices'][0]['text']
                                print(text, end='', flush=True)
                        except json.JSONDecodeError:
                            print(f"解析错误: {data_str}")
            
            return True
        else:
            print(f"错误: {response.text}")
            return False
            
    except KeyboardInterrupt:
        print("\n\n用户中断")
        return True
    except Exception as e:
        print(f"\n流式补全失败: {e}")
        return False


def test_batch_completion(base_url: str = "http://localhost:8000"):
    """测试批量补全"""
    print("\n测试批量补全...")
    
    payload = {
        "prompt": [
            "中国的首都是",
            "法国的首都是",
            "日本的首都是"
        ],
        "max_tokens": 10,
        "temperature": 0.7
    }
    
    try:
        start_time = time.time()
        response = requests.post(f"{base_url}/v1/completions", json=payload)
        elapsed = time.time() - start_time
        
        print(f"状态码: {response.status_code}")
        print(f"响应时间: {elapsed:.3f}秒")
        print(f"批量处理数量: {len(payload['prompt'])}")
        
        if response.status_code == 200:
            data = response.json()
            if 'choices' in data:
                for i, choice in enumerate(data['choices']):
                    print(f"结果 {i}: {choice['text'].strip()}")
            return True
        else:
            print(f"错误: {response.text}")
            return False
            
    except Exception as e:
        print(f"批量补全失败: {e}")
        return False


def test_stats(base_url: str = "http://localhost:8000"):
    """测试统计信息"""
    print("\n测试统计信息...")
    
    try:
        # 获取统计信息
        response = requests.get(f"{base_url}/v1/stats")
        print(f"状态码: {response.status_code}")
        
        if response.status_code == 200:
            stats = response.json()
            print(f"总请求数: {stats.get('total_requests', 0)}")
            print(f"总token数: {stats.get('total_tokens', 0)}")
            print(f"平均延迟: {stats.get('avg_latency', 0):.3f}秒")
            print(f"TPS (tokens/秒): {stats.get('tps', 0):.2f}")
            print(f"RPS (请求/秒): {stats.get('rps', 0):.2f}")
            
            # 重置统计信息
            reset_response = requests.post(f"{base_url}/v1/stats/reset")
            if reset_response.status_code == 200:
                print("统计信息已重置")
            
            return True
        else:
            print(f"错误: {response.text}")
            return False
            
    except Exception as e:
        print(f"统计信息获取失败: {e}")
        return False


def run_all_tests(base_url: str = "http://localhost:8000"):
    """运行所有测试"""
    print("=" * 60)
    print("开始API测试")
    print("=" * 60)
    
    tests = [
        ("健康检查", test_health),
        ("模型信息", test_model_info),
        ("文本补全", test_completion),
        ("聊天补全", test_chat_completion),
        ("批量补全", test_batch_completion),
        ("统计信息", test_stats),
    ]
    
    results = []
    
    for test_name, test_func in tests:
        print(f"\n[{test_name}]")
        success = test_func(base_url)
        results.append((test_name, success))
    
    # 可选的流式测试（需要用户交互）
    print("\n[流式文本补全]")
    print("注意: 此测试需要用户交互，按Ctrl+C停止")
    try:
        success = test_stream_completion(base_url)
        results.append(("流式文本补全", success))
    except Exception as e:
        print(f"流式测试跳过: {e}")
    
    # 显示测试结果
    print("\n" + "=" * 60)
    print("测试结果")
    print("=" * 60)
    
    all_passed = True
    for test_name, success in results:
        status = "✓ 通过" if success else "✗ 失败"
        print(f"{test_name:20} {status}")
        if not success:
            all_passed = False
    
    print("\n" + "=" * 60)
    if all_passed:
        print("所有测试通过!")
    else:
        print("部分测试失败")
    print("=" * 60)
    
    return all_passed


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description='API测试工具')
    parser.add_argument('--url', type=str, default='http://localhost:8000',
                       help='API服务器地址 (默认: http://localhost:8000)')
    parser.add_argument('--test', type=str, choices=['health', 'model', 'completion', 
                                                    'chat', 'stream', 'batch', 'stats', 'all'],
                       default='all', help='要运行的测试')
    
    args = parser.parse_args()
    
    test_mapping = {
        'health': [("健康检查", test_health)],
        'model': [("模型信息", test_model_info)],
        'completion': [("文本补全", test_completion)],
        'chat': [("聊天补全", test_chat_completion)],
        'stream': [("流式文本补全", test_stream_completion)],
        'batch': [("批量补全", test_batch_completion)],
        'stats': [("统计信息", test_stats)],
        'all': None  # 全部测试
    }
    
    if args.test == 'all':
        success = run_all_tests(args.url)
        sys.exit(0 if success else 1)
    else:
        print(f"运行测试: {args.test}")
        print(f"服务器: {args.url}")
        print("=" * 60)
        
        tests = test_mapping[args.test]
        for test_name, test_func in tests:
            print(f"\n[{test_name}]")
            success = test_func(args.url)
            
            if success:
                print(f"{test_name}: ✓ 通过")
            else:
                print(f"{test_name}: ✗ 失败")
                sys.exit(1)


if __name__ == '__main__':
    main()