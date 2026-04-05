#!/usr/bin/env python3
"""
性能基准测试脚本
"""
import time
import json
import requests
import statistics
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Dict, Any
import sys


class Benchmark:
    """性能基准测试类"""
    
    def __init__(self, base_url: str = "http://localhost:8000"):
        """初始化基准测试
        
        Args:
            base_url: API服务器地址
        """
        self.base_url = base_url
        self.results = []
    
    def test_single_request(self, prompt: str, max_tokens: int = 50) -> Dict[str, Any]:
        """测试单个请求
        
        Args:
            prompt: 提示词
            max_tokens: 最大token数
            
        Returns:
            测试结果
        """
        payload = {
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0.7
        }
        
        start_time = time.time()
        try:
            response = requests.post(f"{self.base_url}/v1/completions", json=payload)
            elapsed = time.time() - start_time
            
            if response.status_code == 200:
                data = response.json()
                usage = data.get('usage', {})
                
                result = {
                    "status": "success",
                    "latency": elapsed,
                    "prompt_tokens": usage.get('prompt_tokens', 0),
                    "completion_tokens": usage.get('completion_tokens', 0),
                    "total_tokens": usage.get('total_tokens', 0),
                    "response": data.get('choices', [{}])[0].get('text', '')
                }
            else:
                result = {
                    "status": "error",
                    "latency": elapsed,
                    "error": response.text
                }
                
        except Exception as e:
            result = {
                "status": "exception",
                "latency": time.time() - start_time,
                "error": str(e)
            }
        
        return result
    
    def run_concurrent_test(self, num_requests: int, concurrency: int, 
                           prompt: str = "测试性能") -> Dict[str, Any]:
        """运行并发测试
        
        Args:
            num_requests: 总请求数
            concurrency: 并发数
            prompt: 提示词
            
        Returns:
            测试结果统计
        """
        print(f"开始并发测试: {num_requests}个请求, {concurrency}并发")
        
        results = []
        with ThreadPoolExecutor(max_workers=concurrency) as executor:
            # 提交所有任务
            futures = [executor.submit(self.test_single_request, prompt) 
                      for _ in range(num_requests)]
            
            # 收集结果
            completed = 0
            for future in as_completed(futures):
                result = future.result()
                results.append(result)
                completed += 1
                
                if completed % 10 == 0:
                    print(f"进度: {completed}/{num_requests}")
        
        # 分析结果
        return self._analyze_results(results)
    
    def _analyze_results(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """分析测试结果
        
        Args:
            results: 测试结果列表
            
        Returns:
            分析结果
        """
        successful = [r for r in results if r['status'] == 'success']
        errors = [r for r in results if r['status'] == 'error']
        exceptions = [r for r in results if r['status'] == 'exception']
        
        if not successful:
            return {
                "total_requests": len(results),
                "successful": 0,
                "errors": len(errors),
                "exceptions": len(exceptions),
                "success_rate": 0.0
            }
        
        # 计算延迟统计
        latencies = [r['latency'] for r in successful]
        prompt_tokens = [r['prompt_tokens'] for r in successful]
        completion_tokens = [r['completion_tokens'] for r in successful]
        total_tokens = [r['total_tokens'] for r in successful]
        
        total_time = sum(latencies)
        total_prompt_tokens = sum(prompt_tokens)
        total_completion_tokens = sum(completion_tokens)
        total_all_tokens = sum(total_tokens)
        
        return {
            "total_requests": len(results),
            "successful": len(successful),
            "errors": len(errors),
            "exceptions": len(exceptions),
            "success_rate": len(successful) / len(results),
            
            "latency": {
                "min": min(latencies),
                "max": max(latencies),
                "mean": statistics.mean(latencies),
                "median": statistics.median(latencies),
                "p95": sorted(latencies)[int(len(latencies) * 0.95)],
                "p99": sorted(latencies)[int(len(latencies) * 0.99)]
            },
            
            "throughput": {
                "requests_per_second": len(successful) / total_time if total_time > 0 else 0,
                "tokens_per_second": total_all_tokens / total_time if total_time > 0 else 0,
                "prompt_tokens_per_second": total_prompt_tokens / total_time if total_time > 0 else 0,
                "completion_tokens_per_second": total_completion_tokens / total_time if total_time > 0 else 0
            },
            
            "tokens": {
                "total_prompt": total_prompt_tokens,
                "total_completion": total_completion_tokens,
                "total": total_all_tokens,
                "avg_per_request": total_all_tokens / len(successful) if successful else 0
            }
        }
    
    def run_scalability_test(self, max_concurrency: int = 32, 
                            requests_per_level: int = 100) -> List[Dict[str, Any]]:
        """运行可扩展性测试
        
        Args:
            max_concurrency: 最大并发数
            requests_per_level: 每个并发级别的请求数
            
        Returns:
            各个并发级别的测试结果
        """
        print("开始可扩展性测试")
        print("=" * 60)
        
        results = []
        
        # 测试不同的并发级别
        concurrency_levels = [1, 2, 4, 8, 16, 32]
        concurrency_levels = [c for c in concurrency_levels if c <= max_concurrency]
        
        for concurrency in concurrency_levels:
            print(f"\n测试并发数: {concurrency}")
            
            # 预热
            print("预热...")
            for _ in range(5):
                self.test_single_request("预热")
            
            # 正式测试
            result = self.run_concurrent_test(requests_per_level, concurrency)
            result['concurrency'] = concurrency
            results.append(result)
            
            # 显示当前结果
            self._print_results(result)
            
            # 短暂休息
            time.sleep(2)
        
        return results
    
    def _print_results(self, results: Dict[str, Any]):
        """打印测试结果
        
        Args:
            results: 测试结果
        """
        print(f"成功数: {results['successful']}/{results['total_requests']} "
              f"({results['success_rate']*100:.1f}%)")
        
        latency = results.get('latency', {})
        if latency:
            print(f"延迟: 平均={latency['mean']:.3f}s, "
                  f"中位数={latency['median']:.3f}s, "
                  f"P95={latency['p95']:.3f}s")
        
        throughput = results.get('throughput', {})
        if throughput:
            print(f"吞吐量: {throughput['requests_per_second']:.2f} req/s, "
                  f"{throughput['tokens_per_second']:.2f} tokens/s")
    
    def save_results(self, filename: str):
        """保存测试结果到文件
        
        Args:
            filename: 文件名
        """
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(self.results, f, ensure_ascii=False, indent=2)
        
        print(f"结果已保存到: {filename}")


def test_different_prompts(base_url: str):
    """测试不同长度的提示词"""
    print("测试不同长度的提示词")
    print("=" * 60)
    
    prompts = [
        ("短提示词", "你好"),
        ("中等提示词", "请解释一下人工智能的基本概念"),
        ("长提示词", "深度学习是机器学习的一个分支，它试图模仿人脑的工作方式。"
                    "深度神经网络由多个层次组成，每一层都学习数据的不同特征表示。"
                    "请详细说明深度学习的主要应用领域和技术特点。"),
    ]
    
    benchmark = Benchmark(base_url)
    
    for name, prompt in prompts:
        print(f"\n测试: {name} (长度: {len(prompt)}字符)")
        print(f"提示词: {prompt[:50]}...")
        
        # 运行5次取平均
        latencies = []
        for i in range(5):
            result = benchmark.test_single_request(prompt, max_tokens=50)
            if result['status'] == 'success':
                latencies.append(result['latency'])
                print(f"  第{i+1}次: {result['latency']:.3f}s, "
                      f"tokens: {result['total_tokens']}")
            else:
                print(f"  第{i+1}次: 失败 - {result.get('error', '未知错误')}")
        
        if latencies:
            avg_latency = statistics.mean(latencies)
            print(f"平均延迟: {avg_latency:.3f}s")


def test_different_max_tokens(base_url: str):
    """测试不同的最大token数"""
    print("\n测试不同的最大token数")
    print("=" * 60)
    
    max_tokens_list = [10, 50, 100, 200]
    prompt = "请生成一段关于机器学习的介绍文字"
    
    benchmark = Benchmark(base_url)
    
    for max_tokens in max_tokens_list:
        print(f"\n测试: max_tokens={max_tokens}")
        
        # 运行5次取平均
        latencies = []
        token_counts = []
        
        for i in range(5):
            result = benchmark.test_single_request(prompt, max_tokens=max_tokens)
            if result['status'] == 'success':
                latencies.append(result['latency'])
                token_counts.append(result['completion_tokens'])
                print(f"  第{i+1}次: {result['latency']:.3f}s, "
                      f"生成tokens: {result['completion_tokens']}")
            else:
                print(f"  第{i+1}次: 失败")
        
        if latencies:
            avg_latency = statistics.mean(latencies)
            avg_tokens = statistics.mean(token_counts)
            print(f"平均: 延迟={avg_latency:.3f}s, 生成tokens={avg_tokens:.1f}")


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description='性能基准测试工具')
    parser.add_argument('--url', type=str, default='http://localhost:8000',
                       help='API服务器地址 (默认: http://localhost:8000)')
    parser.add_argument('--requests', type=int, default=100,
                       help='总请求数 (默认: 100)')
    parser.add_argument('--concurrency', type=int, default=10,
                       help='并发数 (默认: 10)')
    parser.add_argument('--scalability', action='store_true',
                       help='运行可扩展性测试')
    parser.add_argument('--prompts', action='store_true',
                       help='测试不同提示词')
    parser.add_argument('--tokens', action='store_true',
                       help='测试不同token数')
    parser.add_argument('--output', type=str,
                       help='结果输出文件')
    
    args = parser.parse_args()
    
    print(f"性能基准测试")
    print(f"服务器: {args.url}")
    print("=" * 60)
    
    # 健康检查
    print("健康检查...")
    try:
        response = requests.get(f"{args.url}/health")
        if response.status_code == 200:
            print("✓ 服务正常")
        else:
            print(f"✗ 服务异常: {response.text}")
            sys.exit(1)
    except Exception as e:
        print(f"✗ 连接失败: {e}")
        sys.exit(1)
    
    benchmark = Benchmark(args.url)
    
    # 运行指定的测试
    if args.prompts:
        test_different_prompts(args.url)
    
    if args.tokens:
        test_different_max_tokens(args.url)
    
    if args.scalability:
        print("\n运行可扩展性测试")
        results = benchmark.run_scalability_test(max_concurrency=args.concurrency,
                                                requests_per_level=args.requests)
        benchmark.results = results
    else:
        print(f"\n运行基准测试: {args.requests}请求, {args.concurrency}并发")
        result = benchmark.run_concurrent_test(args.requests, args.concurrency)
        benchmark.results = [result]
        
        print("\n" + "=" * 60)
        print("测试结果汇总")
        print("=" * 60)
        benchmark._print_results(result)
    
    # 保存结果
    if args.output:
        benchmark.save_results(args.output)


if __name__ == '__main__':
    main()