"""
RAG链模块
使用LCEL（LangChain Expression Language）构建RAG系统
"""

import os
import logging
from typing import List, Dict, Any, Optional
from pathlib import Path

from langchain_openai import ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain.schema import Document
from langchain.schema.runnable import RunnablePassthrough
from langchain.schema.output_parser import StrOutputParser
from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import LLMChainExtractor
from langchain.chains import RetrievalQA
from langchain.schema import BaseRetriever

from .prompts import PromptTemplateManager

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RAGChain:
    """RAG链实现类"""
    
    def __init__(self, 
                 vector_store: Chroma,
                 model_name: str = "gpt-3.5-turbo",
                 temperature: float = 0.1,
                 max_tokens: int = 1000):
        """
        初始化RAG链
        
        Args:
            vector_store: 向量数据库
            model_name: 语言模型名称
            temperature: 温度参数
            max_tokens: 最大token数
        """
        self.vector_store = vector_store
        self.llm = ChatOpenAI(
            model_name=model_name,
            temperature=temperature,
            max_tokens=max_tokens
        )
        self.prompt_manager = PromptTemplateManager()
        self.retriever = self._create_retriever()
        self.chains = {}
        
    def _create_retriever(self, k: int = 4) -> BaseRetriever:
        """
        创建检索器
        
        Args:
            k: 检索文档数量
            
        Returns:
            检索器实例
        """
        # 基础检索器
        base_retriever = self.vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": k}
        )
        
        # 创建上下文压缩检索器（可选）
        try:
            compressor = LLMChainExtractor.from_llm(self.llm)
            retriever = ContextualCompressionRetriever(
                base_compressor=compressor,
                base_retriever=base_retriever
            )
            logger.info("使用上下文压缩检索器")
        except Exception as e:
            logger.warning(f"创建上下文压缩检索器失败: {str(e)}")
            retriever = base_retriever
            
        return retriever
    
    async def create_lcel_chain(self, template_name: str = "custom") -> Any:
        """
        使用LCEL创建RAG链
        
        Args:
            template_name: 提示词模板名称
            
        Returns:
            LCEL链
        """
        # 获取提示词模板
        prompt = self.prompt_manager.get_template(template_name)
        
        # 创建LCEL链
        chain = (
            {"context": self.retriever, "question": RunnablePassthrough()}
            | prompt
            | self.llm
            | StrOutputParser()
        )
        
        self.chains[template_name] = chain
        logger.info(f"创建LCEL链: {template_name}")
        return chain
    
    async def query(self, 
                   question: str, 
                   template_name: str = "custom",
                   k: int = 4) -> Dict[str, Any]:
        """
        查询RAG链
        
        Args:
            question: 用户问题
            template_name: 提示词模板名称
            k: 检索文档数量
            
        Returns:
            查询结果
        """
        try:
            # 确保链存在
            if template_name not in self.chains:
                await self.create_lcel_chain(template_name)
            
            # 执行查询
            chain = self.chains[template_name]
            answer = await chain.ainvoke(question)
            
            # 获取检索的文档
            retrieved_docs = self.retriever.get_relevant_documents(question)
            
            result = {
                "question": question,
                "answer": answer,
                "retrieved_documents": retrieved_docs,
                "template_used": template_name,
                "num_docs_retrieved": len(retrieved_docs)
            }
            
            logger.info(f"查询完成: {question[:50]}...")
            return result
            
        except Exception as e:
            logger.error(f"查询失败: {str(e)}")
            return {
                "question": question,
                "answer": f"查询失败: {str(e)}",
                "retrieved_documents": [],
                "template_used": template_name,
                "num_docs_retrieved": 0,
                "error": str(e)
            }
    
    async def batch_query(self, 
                         questions: List[str], 
                         template_name: str = "custom") -> List[Dict[str, Any]]:
        """
        批量查询
        
        Args:
            questions: 问题列表
            template_name: 提示词模板名称
            
        Returns:
            查询结果列表
        """
        results = []
        
        for i, question in enumerate(questions):
            logger.info(f"处理问题 {i+1}/{len(questions)}: {question[:50]}...")
            result = await self.query(question, template_name)
            results.append(result)
        
        return results
    
    async def compare_templates(self, 
                              question: str, 
                              template_names: List[str] = None) -> Dict[str, Any]:
        """
        比较不同模板的效果
        
        Args:
            question: 测试问题
            template_names: 要比较的模板名称列表
            
        Returns:
            比较结果
        """
        if template_names is None:
            template_names = ["custom", "detailed", "concise", "analytical"]
        
        comparison_results = {}
        
        for template_name in template_names:
            logger.info(f"使用模板 {template_name} 测试问题")
            result = await self.query(question, template_name)
            comparison_results[template_name] = result
        
        return comparison_results
    
    def get_retrieval_stats(self, question: str) -> Dict[str, Any]:
        """
        获取检索统计信息
        
        Args:
            question: 测试问题
            
        Returns:
            检索统计信息
        """
        try:
            # 获取检索文档
            docs = self.retriever.get_relevant_documents(question)
            
            # 计算统计信息
            total_chunks = len(docs)
            total_tokens = sum(len(doc.page_content.split()) for doc in docs)
            avg_chunk_length = total_tokens / total_chunks if total_chunks > 0 else 0
            
            # 分析文档来源
            sources = {}
            for doc in docs:
                source = doc.metadata.get('source', 'unknown')
                sources[source] = sources.get(source, 0) + 1
            
            stats = {
                "question": question,
                "total_chunks_retrieved": total_chunks,
                "total_tokens": total_tokens,
                "average_chunk_length": avg_chunk_length,
                "source_distribution": sources,
                "retrieved_documents": docs
            }
            
            return stats
            
        except Exception as e:
            logger.error(f"获取检索统计信息失败: {str(e)}")
            return {"error": str(e)}
    
    async def test_retrieval_quality(self, 
                                   test_questions: List[str],
                                   expected_keywords: Dict[str, List[str]] = None) -> Dict[str, Any]:
        """
        测试检索质量
        
        Args:
            test_questions: 测试问题列表
            expected_keywords: 期望的关键词字典
            
        Returns:
            检索质量评估结果
        """
        results = []
        
        for question in test_questions:
            # 获取检索统计
            stats = self.get_retrieval_stats(question)
            
            # 计算召回率（如果有期望关键词）
            recall_score = 0
            if expected_keywords and question in expected_keywords:
                expected = set(expected_keywords[question])
                retrieved_text = " ".join([doc.page_content for doc in stats["retrieved_documents"]])
                retrieved_words = set(retrieved_text.lower().split())
                intersection = expected.intersection(retrieved_words)
                recall_score = len(intersection) / len(expected) if expected else 0
            
            result = {
                "question": question,
                "stats": stats,
                "recall_score": recall_score
            }
            results.append(result)
        
        # 计算总体统计
        avg_recall = sum(r["recall_score"] for r in results) / len(results) if results else 0
        avg_chunks = sum(r["stats"]["total_chunks_retrieved"] for r in results) / len(results) if results else 0
        
        return {
            "individual_results": results,
            "average_recall": avg_recall,
            "average_chunks_retrieved": avg_chunks,
            "total_questions_tested": len(test_questions)
        }


class RAGChainBuilder:
    """RAG链构建器"""
    
    @staticmethod
    async def build_from_vector_store(vector_store: Chroma, 
                                    model_name: str = "gpt-3.5-turbo") -> RAGChain:
        """
        从向量数据库构建RAG链
        
        Args:
            vector_store: 向量数据库
            model_name: 语言模型名称
            
        Returns:
            RAG链实例
        """
        rag_chain = RAGChain(vector_store, model_name)
        
        # 预创建常用模板的链
        common_templates = ["custom", "detailed", "concise"]
        for template in common_templates:
            await rag_chain.create_lcel_chain(template)
        
        return rag_chain


# 示例用法
if __name__ == "__main__":
    import asyncio
    from .vector_store import VectorStoreBuilder
    
    async def test_rag_chain():
        # 构建向量数据库
        builder = VectorStoreBuilder()
        vector_store = builder.load_existing_vector_store()
        
        if vector_store is None:
            print("向量数据库不存在，请先构建向量数据库")
            return
        
        # 创建RAG链
        rag_chain = await RAGChainBuilder.build_from_vector_store(vector_store)
        
        # 测试问题
        test_questions = [
            "什么是机器学习？",
            "深度学习与传统机器学习的区别是什么？",
            "如何评估机器学习模型的性能？"
        ]
        
        # 测试单个查询
        result = await rag_chain.query(test_questions[0], "custom")
        print(f"查询结果: {result['answer']}")
        
        # 测试模板比较
        comparison = await rag_chain.compare_templates(test_questions[0])
        for template, result in comparison.items():
            print(f"\n{template} 模板结果:")
            print(result['answer'][:200] + "...")
        
        # 测试检索质量
        quality_results = await rag_chain.test_retrieval_quality(test_questions)
        print(f"\n检索质量评估:")
        print(f"平均召回率: {quality_results['average_recall']:.2f}")
        print(f"平均检索文档数: {quality_results['average_chunks_retrieved']:.2f}")
    
    # 运行测试
    asyncio.run(test_rag_chain())
