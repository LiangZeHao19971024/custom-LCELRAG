"""
评估模块
用于评估RAG系统的召回率和生成质量
"""

import json
import logging
import re
from typing import List, Dict, Any, Optional
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

from langchain_openai import ChatOpenAI
from langchain.schema import Document

from .prompts import PromptTemplates

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RAGEvaluator:
    """RAG系统评估器"""
    
    def __init__(self, llm_model: str = "gpt-3.5-turbo"):
        """
        初始化评估器
        
        Args:
            llm_model: 用于评估的语言模型
        """
        self.llm = ChatOpenAI(model_name=llm_model, temperature=0)
        self.evaluation_prompt = PromptTemplates.get_evaluation_prompt()
        
    def calculate_recall(self, 
                        retrieved_docs: List[Document], 
                        expected_keywords: List[str]) -> float:
        """
        计算召回率
        
        Args:
            retrieved_docs: 检索到的文档
            expected_keywords: 期望的关键词列表
            
        Returns:
            召回率分数
        """
        if not retrieved_docs or not expected_keywords:
            return 0.0
        
        # 合并检索文档的文本
        retrieved_text = " ".join([doc.page_content for doc in retrieved_docs]).lower()
        
        # 计算关键词匹配
        expected_set = set(expected_keywords)
        retrieved_words = set(re.findall(r'\w+', retrieved_text))
        
        intersection = expected_set.intersection(retrieved_words)
        recall = len(intersection) / len(expected_set) if expected_set else 0
        
        return recall
    
    def calculate_precision(self, 
                           retrieved_docs: List[Document], 
                           expected_keywords: List[str]) -> float:
        """
        计算精确率
        
        Args:
            retrieved_docs: 检索到的文档
            expected_keywords: 期望的关键词列表
            
        Returns:
            精确率分数
        """
        if not retrieved_docs:
            return 0.0
        
        # 合并检索文档的文本
        retrieved_text = " ".join([doc.page_content for doc in retrieved_docs]).lower()
        retrieved_words = set(re.findall(r'\w+', retrieved_text))
        
        if not retrieved_words:
            return 0.0
        
        # 计算关键词匹配
        expected_set = set(expected_keywords)
        intersection = expected_set.intersection(retrieved_words)
        precision = len(intersection) / len(retrieved_words) if retrieved_words else 0
        
        return precision
    
    def calculate_f1_score(self, precision: float, recall: float) -> float:
        """
        计算F1分数
        
        Args:
            precision: 精确率
            recall: 召回率
            
        Returns:
            F1分数
        """
        if precision + recall == 0:
            return 0.0
        return 2 * (precision * recall) / (precision + recall)
    
    async def evaluate_answer_quality(self, 
                                    question: str, 
                                    context: str, 
                                    answer: str) -> Dict[str, Any]:
        """
        评估回答质量
        
        Args:
            question: 用户问题
            context: 上下文信息
            answer: 生成的回答
            
        Returns:
            评估结果
        """
        try:
            # 使用LLM评估回答质量
            evaluation_chain = self.evaluation_prompt | self.llm
            
            result = await evaluation_chain.ainvoke({
                "question": question,
                "context": context,
                "answer": answer
            })
            
            # 解析评估结果
            scores = self._parse_evaluation_result(result)
            
            return {
                "question": question,
                "answer": answer,
                "evaluation_text": result,
                "scores": scores,
                "overall_score": np.mean(list(scores.values())) if scores else 0
            }
            
        except Exception as e:
            logger.error(f"评估回答质量失败: {str(e)}")
            return {
                "question": question,
                "answer": answer,
                "error": str(e),
                "scores": {},
                "overall_score": 0
            }
    
    def _parse_evaluation_result(self, evaluation_text: str) -> Dict[str, float]:
        """
        解析评估结果文本
        
        Args:
            evaluation_text: 评估结果文本
            
        Returns:
            解析后的分数字典
        """
        scores = {}
        
        # 使用正则表达式提取分数
        patterns = {
            "relevance": r"相关性：(\d+)/10",
            "accuracy": r"准确性：(\d+)/10",
            "completeness": r"完整性：(\d+)/10",
            "fluency": r"流畅性：(\d+)/10",
            "usefulness": r"有用性：(\d+)/10"
        }
        
        for metric, pattern in patterns.items():
            match = re.search(pattern, evaluation_text)
            if match:
                scores[metric] = float(match.group(1))
        
        return scores
    
    async def evaluate_rag_system(self, 
                                test_results: List[Dict[str, Any]],
                                expected_keywords: Dict[str, List[str]] = None) -> Dict[str, Any]:
        """
        评估RAG系统整体性能
        
        Args:
            test_results: 测试结果列表
            expected_keywords: 期望关键词字典
            
        Returns:
            系统评估结果
        """
        evaluation_results = []
        
        for result in test_results:
            question = result["question"]
            answer = result["answer"]
            retrieved_docs = result.get("retrieved_documents", [])
            
            # 计算检索指标
            retrieval_metrics = {}
            if expected_keywords and question in expected_keywords:
                expected = expected_keywords[question]
                recall = self.calculate_recall(retrieved_docs, expected)
                precision = self.calculate_precision(retrieved_docs, expected)
                f1 = self.calculate_f1_score(precision, recall)
                
                retrieval_metrics = {
                    "recall": recall,
                    "precision": precision,
                    "f1_score": f1
                }
            
            # 评估回答质量
            context = " ".join([doc.page_content for doc in retrieved_docs])
            quality_evaluation = await self.evaluate_answer_quality(question, context, answer)
            
            evaluation_result = {
                "question": question,
                "template_used": result.get("template_used", "unknown"),
                "num_docs_retrieved": len(retrieved_docs),
                "retrieval_metrics": retrieval_metrics,
                "quality_evaluation": quality_evaluation,
                "answer": answer
            }
            
            evaluation_results.append(evaluation_result)
        
        # 计算总体统计
        overall_stats = self._calculate_overall_statistics(evaluation_results)
        
        return {
            "individual_results": evaluation_results,
            "overall_statistics": overall_stats,
            "evaluation_timestamp": datetime.now().isoformat()
        }
    
    def _calculate_overall_statistics(self, evaluation_results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        计算总体统计信息
        
        Args:
            evaluation_results: 评估结果列表
            
        Returns:
            总体统计信息
        """
        if not evaluation_results:
            return {}
        
        # 检索指标统计
        recalls = [r["retrieval_metrics"].get("recall", 0) for r in evaluation_results if "retrieval_metrics" in r]
        precisions = [r["retrieval_metrics"].get("precision", 0) for r in evaluation_results if "retrieval_metrics" in r]
        f1_scores = [r["retrieval_metrics"].get("f1_score", 0) for r in evaluation_results if "retrieval_metrics" in r]
        
        # 质量评估统计
        quality_scores = [r["quality_evaluation"].get("overall_score", 0) for r in evaluation_results]
        
        # 文档检索统计
        num_docs = [r["num_docs_retrieved"] for r in evaluation_results]
        
        stats = {
            "total_questions": len(evaluation_results),
            "average_recall": np.mean(recalls) if recalls else 0,
            "average_precision": np.mean(precisions) if precisions else 0,
            "average_f1_score": np.mean(f1_scores) if f1_scores else 0,
            "average_quality_score": np.mean(quality_scores) if quality_scores else 0,
            "average_docs_retrieved": np.mean(num_docs) if num_docs else 0,
            "std_recall": np.std(recalls) if recalls else 0,
            "std_precision": np.std(precisions) if precisions else 0,
            "std_quality_score": np.std(quality_scores) if quality_scores else 0
        }
        
        return stats
    
    def compare_templates(self, 
                         template_comparison_results: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
        """
        比较不同模板的性能
        
        Args:
            template_comparison_results: 模板比较结果
            
        Returns:
            模板比较分析结果
        """
        template_stats = {}
        
        for template_name, results in template_comparison_results.items():
            if not results:
                continue
            
            # 计算该模板的统计信息
            quality_scores = [r["quality_evaluation"].get("overall_score", 0) for r in results]
            num_docs = [r["num_docs_retrieved"] for r in results]
            
            recalls = []
            precisions = []
            for r in results:
                if "retrieval_metrics" in r:
                    recalls.append(r["retrieval_metrics"].get("recall", 0))
                    precisions.append(r["retrieval_metrics"].get("precision", 0))
            
            template_stats[template_name] = {
                "average_quality_score": np.mean(quality_scores) if quality_scores else 0,
                "average_recall": np.mean(recalls) if recalls else 0,
                "average_precision": np.mean(precisions) if precisions else 0,
                "average_docs_retrieved": np.mean(num_docs) if num_docs else 0,
                "std_quality_score": np.std(quality_scores) if quality_scores else 0,
                "num_questions": len(results)
            }
        
        return template_stats
    
    def generate_evaluation_report(self, 
                                 evaluation_results: Dict[str, Any],
                                 output_path: str = "./results/evaluation_report.json") -> str:
        """
        生成评估报告
        
        Args:
            evaluation_results: 评估结果
            output_path: 输出路径
            
        Returns:
            报告文件路径
        """
        # 确保输出目录存在
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        
        # 保存详细结果
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(evaluation_results, f, ensure_ascii=False, indent=2)
        
        # 生成摘要报告
        summary_path = output_path.replace('.json', '_summary.txt')
        self._generate_summary_report(evaluation_results, summary_path)
        
        logger.info(f"评估报告已保存到: {output_path}")
        return output_path
    
    def _generate_summary_report(self, 
                               evaluation_results: Dict[str, Any], 
                               output_path: str):
        """
        生成摘要报告
        
        Args:
            evaluation_results: 评估结果
            output_path: 输出路径
        """
        stats = evaluation_results.get("overall_statistics", {})
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write("RAG系统评估报告摘要\n")
            f.write("=" * 50 + "\n\n")
            
            f.write(f"评估时间: {evaluation_results.get('evaluation_timestamp', 'N/A')}\n")
            f.write(f"测试问题数量: {stats.get('total_questions', 0)}\n\n")
            
            f.write("检索性能指标:\n")
            f.write(f"  平均召回率: {stats.get('average_recall', 0):.3f}\n")
            f.write(f"  平均精确率: {stats.get('average_precision', 0):.3f}\n")
            f.write(f"  平均F1分数: {stats.get('average_f1_score', 0):.3f}\n")
            f.write(f"  平均检索文档数: {stats.get('average_docs_retrieved', 0):.1f}\n\n")
            
            f.write("生成质量指标:\n")
            f.write(f"  平均质量分数: {stats.get('average_quality_score', 0):.3f}\n")
            f.write(f"  质量分数标准差: {stats.get('std_quality_score', 0):.3f}\n\n")
            
            # 添加详细结果
            f.write("详细结果:\n")
            for i, result in enumerate(evaluation_results.get("individual_results", []), 1):
                f.write(f"\n问题 {i}: {result['question']}\n")
                f.write(f"  模板: {result['template_used']}\n")
                f.write(f"  检索文档数: {result['num_docs_retrieved']}\n")
                f.write(f"  质量分数: {result['quality_evaluation'].get('overall_score', 0):.2f}\n")
                if "retrieval_metrics" in result:
                    metrics = result["retrieval_metrics"]
                    f.write(f"  召回率: {metrics.get('recall', 0):.3f}\n")
                    f.write(f"  精确率: {metrics.get('precision', 0):.3f}\n")
                    f.write(f"  F1分数: {metrics.get('f1_score', 0):.3f}\n")
    
    def create_visualization(self, 
                           evaluation_results: Dict[str, Any],
                           output_dir: str = "./results") -> List[str]:
        """
        创建可视化图表
        
        Args:
            evaluation_results: 评估结果
            output_dir: 输出目录
            
        Returns:
            生成的图表文件路径列表
        """
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        results = evaluation_results.get("individual_results", [])
        if not results:
            return []
        
        # 设置中文字体
        plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False
        
        generated_files = []
        
        # 1. 质量分数分布图
        quality_scores = [r["quality_evaluation"].get("overall_score", 0) for r in results]
        plt.figure(figsize=(10, 6))
        plt.hist(quality_scores, bins=10, alpha=0.7, color='skyblue', edgecolor='black')
        plt.xlabel('质量分数')
        plt.ylabel('频次')
        plt.title('回答质量分数分布')
        plt.grid(True, alpha=0.3)
        
        quality_plot_path = f"{output_dir}/quality_distribution.png"
        plt.savefig(quality_plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        generated_files.append(quality_plot_path)
        
        # 2. 检索性能散点图
        recalls = []
        precisions = []
        for r in results:
            if "retrieval_metrics" in r:
                recalls.append(r["retrieval_metrics"].get("recall", 0))
                precisions.append(r["retrieval_metrics"].get("precision", 0))
        
        if recalls and precisions:
            plt.figure(figsize=(10, 6))
            plt.scatter(recalls, precisions, alpha=0.6, color='red')
            plt.xlabel('召回率')
            plt.ylabel('精确率')
            plt.title('召回率 vs 精确率')
            plt.grid(True, alpha=0.3)
            
            retrieval_plot_path = f"{output_dir}/retrieval_performance.png"
            plt.savefig(retrieval_plot_path, dpi=300, bbox_inches='tight')
            plt.close()
            generated_files.append(retrieval_plot_path)
        
        # 3. 模板性能比较图（如果有多个模板）
        templates = set(r["template_used"] for r in results)
        if len(templates) > 1:
            template_stats = {}
            for template in templates:
                template_results = [r for r in results if r["template_used"] == template]
                quality_scores = [r["quality_evaluation"].get("overall_score", 0) for r in template_results]
                template_stats[template] = np.mean(quality_scores) if quality_scores else 0
            
            plt.figure(figsize=(10, 6))
            templates_list = list(template_stats.keys())
            scores_list = list(template_stats.values())
            
            bars = plt.bar(templates_list, scores_list, color=['skyblue', 'lightgreen', 'lightcoral', 'gold'])
            plt.xlabel('提示词模板')
            plt.ylabel('平均质量分数')
            plt.title('不同提示词模板的性能比较')
            plt.xticks(rotation=45)
            
            # 添加数值标签
            for bar, score in zip(bars, scores_list):
                plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                        f'{score:.3f}', ha='center', va='bottom')
            
            template_plot_path = f"{output_dir}/template_comparison.png"
            plt.savefig(template_plot_path, dpi=300, bbox_inches='tight')
            plt.close()
            generated_files.append(template_plot_path)
        
        logger.info(f"生成了 {len(generated_files)} 个可视化图表")
        return generated_files


# 示例用法
if __name__ == "__main__":
    import asyncio
    
    async def test_evaluator():
        # 创建评估器
        evaluator = RAGEvaluator()
        
        # 模拟测试结果
        test_results = [
            {
                "question": "什么是机器学习？",
                "answer": "机器学习是人工智能的一个分支，它使计算机能够在没有明确编程的情况下学习和改进。",
                "retrieved_documents": [
                    Document(page_content="机器学习是人工智能的一个分支...", metadata={})
                ],
                "template_used": "custom",
                "num_docs_retrieved": 1
            }
        ]
        
        # 期望关键词
        expected_keywords = {
            "什么是机器学习？": ["机器学习", "人工智能", "学习", "改进"]
        }
        
        # 评估系统
        evaluation_results = await evaluator.evaluate_rag_system(test_results, expected_keywords)
        
        # 生成报告
        report_path = evaluator.generate_evaluation_report(evaluation_results)
        print(f"评估报告已生成: {report_path}")
        
        # 创建可视化
        viz_files = evaluator.create_visualization(evaluation_results)
        print(f"可视化图表已生成: {viz_files}")
    
    # 运行测试
    asyncio.run(test_evaluator())
