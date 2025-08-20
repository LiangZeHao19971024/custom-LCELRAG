"""
简化测试脚本
用于快速验证RAG系统的基本功能
"""

import asyncio
import os
from src.vector_store import VectorStoreBuilder, create_sample_data
from src.rag_chain import RAGChainBuilder
from src.evaluation import RAGEvaluator

async def simple_test():
    """简化的测试函数"""
    print("开始简化测试...")
    
    try:
        # 1. 创建示例数据
        print("1. 创建示例数据...")
        create_sample_data()
        
        # 2. 构建向量数据库
        print("2. 构建向量数据库...")
        builder = VectorStoreBuilder()
        vector_store = builder.build_from_sources()
        
        if vector_store is None:
            print("向量数据库构建失败")
            return
        
        print(f"向量数据库构建成功，包含 {vector_store._collection.count()} 个文档")
        
        # 3. 创建RAG链
        print("3. 创建RAG链...")
        rag_chain = await RAGChainBuilder.build_from_vector_store(vector_store)
        
        # 4. 测试问题
        test_questions = [
            "什么是机器学习？",
            "深度学习与传统机器学习的区别是什么？",
            "如何评估机器学习模型的性能？"
        ]
        
        print("4. 测试问题...")
        for i, question in enumerate(test_questions, 1):
            print(f"\n问题 {i}: {question}")
            
            # 使用不同模板测试
            templates = ["custom", "detailed", "concise"]
            for template in templates:
                try:
                    result = await rag_chain.query(question, template)
                    print(f"  {template} 模板回答: {result['answer'][:100]}...")
                    print(f"  检索文档数: {result['num_docs_retrieved']}")
                except Exception as e:
                    print(f"  {template} 模板测试失败: {str(e)}")
        
        # 5. 测试检索质量
        print("\n5. 测试检索质量...")
        quality_results = await rag_chain.test_retrieval_quality(test_questions)
        print(f"平均召回率: {quality_results['average_recall']:.3f}")
        print(f"平均检索文档数: {quality_results['average_chunks_retrieved']:.1f}")
        
        print("\n简化测试完成！")
        
    except Exception as e:
        print(f"测试过程中出现错误: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    # 检查环境变量
    if not os.getenv("OPENAI_API_KEY"):
        print("警告: 未设置OPENAI_API_KEY环境变量")
        print("请设置环境变量: export OPENAI_API_KEY=your_api_key_here")
        print("或者创建.env文件并添加: OPENAI_API_KEY=your_api_key_here")
    
    # 运行简化测试
    asyncio.run(simple_test())
