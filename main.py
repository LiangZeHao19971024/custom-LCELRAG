"""
RAG系统主程序
整合向量数据库构建、RAG链测试和评估功能
"""

import asyncio
import os
import logging
from pathlib import Path
from typing import List, Dict, Any
import json

from src.vector_store import VectorStoreBuilder, create_sample_data
from src.rag_chain import RAGChainBuilder
from src.evaluation import RAGEvaluator
from src.prompts import PromptTemplateManager

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class RAGSystem:
    """RAG系统主类"""
    
    def __init__(self):
        """初始化RAG系统"""
        self.vector_store = None
        self.rag_chain = None
        self.evaluator = None
        self.prompt_manager = None
        
    async def setup(self, 
                   web_urls: List[str] = None,
                   local_directory: str = "./data/documents",
                   model_name: str = "gpt-3.5-turbo"):
        """
        设置RAG系统
        
        Args:
            web_urls: 网页URL列表
            local_directory: 本地文档目录
            model_name: 语言模型名称
        """
        logger.info("开始设置RAG系统...")
        
        # 1. 构建向量数据库
        await self._build_vector_store(web_urls, local_directory)
        
        # 2. 创建RAG链
        await self._create_rag_chain(model_name)
        
        # 3. 初始化评估器
        self.evaluator = RAGEvaluator(model_name)
        
        # 4. 初始化提示词模板管理器
        self.prompt_manager = PromptTemplateManager()
        await self.prompt_manager.load_hub_template()
        
        logger.info("RAG系统设置完成")
    
    async def _build_vector_store(self, web_urls: List[str], local_directory: str):
        """构建向量数据库"""
        logger.info("构建向量数据库...")
        
        # 检查是否已存在向量数据库
        builder = VectorStoreBuilder()
        self.vector_store = builder.load_existing_vector_store()
        
        if self.vector_store is None:
            logger.info("向量数据库不存在，开始构建...")
            
            # 创建示例数据（如果目录为空）
            if not os.path.exists(local_directory) or not os.listdir(local_directory):
                logger.info("创建示例数据...")
                create_sample_data()
            
            # 构建向量数据库
            self.vector_store = builder.build_from_sources(
                web_urls=web_urls,
                local_directory=local_directory
            )
            
            if self.vector_store is None:
                raise Exception("向量数据库构建失败")
        
        logger.info(f"向量数据库准备完成，包含 {self.vector_store._collection.count()} 个文档")
    
    async def _create_rag_chain(self, model_name: str):
        """创建RAG链"""
        logger.info("创建RAG链...")
        
        if self.vector_store is None:
            raise Exception("向量数据库未初始化")
        
        self.rag_chain = await RAGChainBuilder.build_from_vector_store(
            self.vector_store, 
            model_name
        )
        
        logger.info("RAG链创建完成")
    
    def load_test_questions(self, file_path: str = "./tests/test_questions.txt") -> List[str]:
        """
        加载测试问题
        
        Args:
            file_path: 测试问题文件路径
            
        Returns:
            问题列表
        """
        questions = []
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
                
            # 提取问题（以"##"开头的行）
            lines = content.split('\n')
            for line in lines:
                line = line.strip()
                if line.startswith('## 问题'):
                    # 提取问题内容
                    question_start = line.find('：') + 1
                    if question_start > 0:
                        question = line[question_start:].strip()
                        questions.append(question)
        
        except FileNotFoundError:
            logger.warning(f"测试问题文件不存在: {file_path}")
            # 使用默认问题
            questions = [
                "什么是机器学习？",
                "深度学习与传统机器学习的区别是什么？",
                "如何评估机器学习模型的性能？"
            ]
        
        logger.info(f"加载了 {len(questions)} 个测试问题")
        return questions
    
    async def run_single_test(self, question: str, template_name: str = "custom") -> Dict[str, Any]:
        """
        运行单个测试
        
        Args:
            question: 测试问题
            template_name: 提示词模板名称
            
        Returns:
            测试结果
        """
        logger.info(f"测试问题: {question[:50]}...")
        
        result = await self.rag_chain.query(question, template_name)
        
        # 获取检索统计
        retrieval_stats = self.rag_chain.get_retrieval_stats(question)
        result["retrieval_stats"] = retrieval_stats
        
        return result
    
    async def run_comprehensive_test(self, 
                                   questions: List[str],
                                   template_names: List[str] = None) -> Dict[str, Any]:
        """
        运行综合测试
        
        Args:
            questions: 测试问题列表
            template_names: 要测试的模板名称列表
            
        Returns:
            综合测试结果
        """
        if template_names is None:
            template_names = ["custom", "detailed", "concise", "analytical"]
        
        logger.info(f"开始综合测试，问题数量: {len(questions)}, 模板数量: {len(template_names)}")
        
        all_results = {}
        
        for template_name in template_names:
            logger.info(f"测试模板: {template_name}")
            template_results = []
            
            for question in questions:
                result = await self.run_single_test(question, template_name)
                template_results.append(result)
            
            all_results[template_name] = template_results
        
        return all_results
    
    async def evaluate_results(self, 
                             test_results: Dict[str, List[Dict[str, Any]]],
                             expected_keywords: Dict[str, List[str]] = None) -> Dict[str, Any]:
        """
        评估测试结果
        
        Args:
            test_results: 测试结果
            expected_keywords: 期望关键词字典
            
        Returns:
            评估结果
        """
        logger.info("开始评估测试结果...")
        
        # 合并所有结果用于评估
        all_results = []
        for template_name, results in test_results.items():
            all_results.extend(results)
        
        # 评估系统性能
        evaluation_results = await self.evaluator.evaluate_rag_system(
            all_results, 
            expected_keywords
        )
        
        # 比较不同模板的性能
        template_comparison = self.evaluator.compare_templates(test_results)
        evaluation_results["template_comparison"] = template_comparison
        
        return evaluation_results
    
    def save_results(self, 
                    test_results: Dict[str, List[Dict[str, Any]]],
                    evaluation_results: Dict[str, Any],
                    output_dir: str = "./results"):
        """
        保存测试和评估结果
        
        Args:
            test_results: 测试结果
            evaluation_results: 评估结果
            output_dir: 输出目录
        """
        # 确保输出目录存在
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        # 保存测试结果
        test_results_path = f"{output_dir}/test_results.json"
        with open(test_results_path, 'w', encoding='utf-8') as f:
            json.dump(test_results, f, ensure_ascii=False, indent=2)
        
        # 保存评估结果
        evaluation_results_path = f"{output_dir}/evaluation_results.json"
        with open(evaluation_results_path, 'w', encoding='utf-8') as f:
            json.dump(evaluation_results, f, ensure_ascii=False, indent=2)
        
        # 生成评估报告
        report_path = self.evaluator.generate_evaluation_report(
            evaluation_results, 
            f"{output_dir}/evaluation_report.json"
        )
        
        # 创建可视化图表
        viz_files = self.evaluator.create_visualization(evaluation_results, output_dir)
        
        logger.info(f"结果已保存到: {output_dir}")
        logger.info(f"评估报告: {report_path}")
        logger.info(f"可视化图表: {viz_files}")
        
        return {
            "test_results": test_results_path,
            "evaluation_results": evaluation_results_path,
            "evaluation_report": report_path,
            "visualization_files": viz_files
        }
    
    def print_summary(self, evaluation_results: Dict[str, Any]):
        """打印测试摘要"""
        stats = evaluation_results.get("overall_statistics", {})
        template_comparison = evaluation_results.get("template_comparison", {})
        
        print("\n" + "="*60)
        print("RAG系统测试摘要")
        print("="*60)
        
        print(f"\n总体性能:")
        print(f"  测试问题数量: {stats.get('total_questions', 0)}")
        print(f"  平均召回率: {stats.get('average_recall', 0):.3f}")
        print(f"  平均精确率: {stats.get('average_precision', 0):.3f}")
        print(f"  平均F1分数: {stats.get('average_f1_score', 0):.3f}")
        print(f"  平均质量分数: {stats.get('average_quality_score', 0):.3f}")
        print(f"  平均检索文档数: {stats.get('average_docs_retrieved', 0):.1f}")
        
        if template_comparison:
            print(f"\n模板性能比较:")
            for template_name, template_stats in template_comparison.items():
                print(f"  {template_name}:")
                print(f"    平均质量分数: {template_stats.get('average_quality_score', 0):.3f}")
                print(f"    平均召回率: {template_stats.get('average_recall', 0):.3f}")
                print(f"    平均精确率: {template_stats.get('average_precision', 0):.3f}")
        
        print("\n" + "="*60)


async def main():
    """主函数"""
    print("RAG系统测试程序")
    print("="*50)
    
    # 创建RAG系统
    rag_system = RAGSystem()
    
    try:
        # 设置系统
        web_urls = [
            "https://en.wikipedia.org/wiki/Machine_learning",
            "https://en.wikipedia.org/wiki/Deep_learning",
            "https://en.wikipedia.org/wiki/Artificial_intelligence"
        ]
        
        await rag_system.setup(web_urls=web_urls)
        
        # 加载测试问题
        questions = rag_system.load_test_questions()
        
        # 定义期望关键词（用于计算召回率）
        expected_keywords = {
            "什么是机器学习？": ["机器学习", "人工智能", "算法", "数据", "学习", "预测"],
            "深度学习与传统机器学习的区别是什么？": ["深度学习", "传统机器学习", "神经网络", "特征工程", "数据量", "计算"],
            "如何评估机器学习模型的性能？": ["评估", "性能", "指标", "准确率", "召回率", "精确率", "F1", "交叉验证"]
        }
        
        # 运行综合测试
        print("\n开始运行综合测试...")
        test_results = await rag_system.run_comprehensive_test(questions)
        
        # 评估结果
        print("\n开始评估结果...")
        evaluation_results = await rag_system.evaluate_results(test_results, expected_keywords)
        
        # 保存结果
        print("\n保存结果...")
        saved_files = rag_system.save_results(test_results, evaluation_results)
        
        # 打印摘要
        rag_system.print_summary(evaluation_results)
        
        print(f"\n测试完成！结果已保存到: {saved_files}")
        
    except Exception as e:
        logger.error(f"测试过程中出现错误: {str(e)}")
        raise


if __name__ == "__main__":
    # 检查环境变量
    if not os.getenv("OPENAI_API_KEY"):
        print("警告: 未设置OPENAI_API_KEY环境变量")
        print("请设置环境变量或创建.env文件")
        print("示例: export OPENAI_API_KEY=your_api_key_here")
    
    # 运行主程序
    asyncio.run(main())
