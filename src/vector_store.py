"""
向量数据库构建模块
支持从线上文档和离线文件构建向量数据库
"""

import os
import requests
from typing import List, Dict, Any, Optional
from pathlib import Path
import logging

from langchain_community.document_loaders import (
    WebBaseLoader,
    PyPDFLoader,
    Docx2txtLoader,
    TextLoader,
    DirectoryLoader
)
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
from bs4 import BeautifulSoup

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class VectorStoreBuilder:
    """向量数据库构建器"""
    
    def __init__(self, embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"):
        """
        初始化向量数据库构建器
        
        Args:
            embedding_model: 嵌入模型名称
        """
        self.embedding_model = embedding_model
        self.embeddings = HuggingFaceEmbeddings(model_name=embedding_model)
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
        )
        
    def load_web_documents(self, urls: List[str]) -> List[Document]:
        """
        从网页加载文档
        
        Args:
            urls: 网页URL列表
            
        Returns:
            文档列表
        """
        documents = []
        
        for url in urls:
            try:
                logger.info(f"正在加载网页: {url}")
                loader = WebBaseLoader(url)
                docs = loader.load()
                
                # 清理HTML标签
                for doc in docs:
                    soup = BeautifulSoup(doc.page_content, 'html.parser')
                    doc.page_content = soup.get_text()
                    doc.metadata['source'] = url
                    doc.metadata['type'] = 'web'
                
                documents.extend(docs)
                logger.info(f"成功加载网页: {url}, 文档数量: {len(docs)}")
                
            except Exception as e:
                logger.error(f"加载网页失败 {url}: {str(e)}")
                continue
                
        return documents
    
    def load_local_documents(self, directory: str) -> List[Document]:
        """
        从本地目录加载文档
        
        Args:
            directory: 文档目录路径
            
        Returns:
            文档列表
        """
        documents = []
        doc_dir = Path(directory)
        
        if not doc_dir.exists():
            logger.warning(f"文档目录不存在: {directory}")
            return documents
            
        # 支持的文档类型
        loaders = {
            "*.pdf": PyPDFLoader,
            "*.docx": Docx2txtLoader,
            "*.txt": TextLoader,
        }
        
        for pattern, loader_class in loaders.items():
            try:
                loader = DirectoryLoader(
                    directory,
                    glob=pattern,
                    loader_cls=loader_class,
                    show_progress=True
                )
                docs = loader.load()
                
                for doc in docs:
                    doc.metadata['type'] = 'local'
                    
                documents.extend(docs)
                logger.info(f"从 {pattern} 加载了 {len(docs)} 个文档")
                
            except Exception as e:
                logger.error(f"加载 {pattern} 文档失败: {str(e)}")
                continue
                
        return documents
    
    def split_documents(self, documents: List[Document]) -> List[Document]:
        """
        分割文档为小块
        
        Args:
            documents: 原始文档列表
            
        Returns:
            分割后的文档列表
        """
        logger.info(f"开始分割 {len(documents)} 个文档")
        split_docs = self.text_splitter.split_documents(documents)
        logger.info(f"分割完成，共 {len(split_docs)} 个文档块")
        return split_docs
    
    def create_vector_store(self, documents: List[Document], persist_directory: str = "./data/vector_db") -> Chroma:
        """
        创建向量数据库
        
        Args:
            documents: 文档列表
            persist_directory: 持久化目录
            
        Returns:
            Chroma向量数据库实例
        """
        logger.info(f"开始创建向量数据库，文档数量: {len(documents)}")
        
        # 确保目录存在
        os.makedirs(persist_directory, exist_ok=True)
        
        # 创建向量数据库
        vector_store = Chroma.from_documents(
            documents=documents,
            embedding=self.embeddings,
            persist_directory=persist_directory
        )
        
        # 持久化
        vector_store.persist()
        
        logger.info(f"向量数据库创建完成，保存在: {persist_directory}")
        return vector_store
    
    def build_from_sources(self, 
                          web_urls: Optional[List[str]] = None,
                          local_directory: str = "./data/documents",
                          persist_directory: str = "./data/vector_db") -> Chroma:
        """
        从多个源构建向量数据库
        
        Args:
            web_urls: 网页URL列表
            local_directory: 本地文档目录
            persist_directory: 向量数据库持久化目录
            
        Returns:
            Chroma向量数据库实例
        """
        all_documents = []
        
        # 加载网页文档
        if web_urls:
            web_docs = self.load_web_documents(web_urls)
            all_documents.extend(web_docs)
            logger.info(f"加载了 {len(web_docs)} 个网页文档")
        
        # 加载本地文档
        local_docs = self.load_local_documents(local_directory)
        all_documents.extend(local_docs)
        logger.info(f"加载了 {len(local_docs)} 个本地文档")
        
        if not all_documents:
            logger.warning("没有加载到任何文档")
            return None
        
        # 分割文档
        split_docs = self.split_documents(all_documents)
        
        # 创建向量数据库
        vector_store = self.create_vector_store(split_docs, persist_directory)
        
        return vector_store
    
    def load_existing_vector_store(self, persist_directory: str = "./data/vector_db") -> Optional[Chroma]:
        """
        加载已存在的向量数据库
        
        Args:
            persist_directory: 向量数据库目录
            
        Returns:
            Chroma向量数据库实例，如果不存在则返回None
        """
        if not os.path.exists(persist_directory):
            logger.warning(f"向量数据库目录不存在: {persist_directory}")
            return None
            
        try:
            vector_store = Chroma(
                persist_directory=persist_directory,
                embedding_function=self.embeddings
            )
            logger.info(f"成功加载向量数据库: {persist_directory}")
            return vector_store
        except Exception as e:
            logger.error(f"加载向量数据库失败: {str(e)}")
            return None


def create_sample_data():
    """创建示例数据"""
    
    # 创建示例文档
    sample_docs = [
        {
            "content": """
            机器学习是人工智能的一个分支，它使计算机能够在没有明确编程的情况下学习和改进。
            机器学习算法通过分析数据来识别模式，并使用这些模式来做出预测或决策。
            常见的机器学习类型包括监督学习、无监督学习和强化学习。
            """,
            "metadata": {"source": "sample", "type": "local", "title": "机器学习基础"}
        },
        {
            "content": """
            深度学习是机器学习的一个子集，它使用多层神经网络来模拟人脑的学习过程。
            深度学习在图像识别、自然语言处理、语音识别等领域取得了突破性进展。
            常见的深度学习架构包括卷积神经网络(CNN)、循环神经网络(RNN)和Transformer。
            """,
            "metadata": {"source": "sample", "type": "local", "title": "深度学习介绍"}
        },
        {
            "content": """
            模型评估是机器学习流程中的重要环节，用于衡量模型在未见数据上的表现。
            常用的评估指标包括准确率、精确率、召回率、F1分数等。
            交叉验证和混淆矩阵是评估模型性能的重要工具。
            """,
            "metadata": {"source": "sample", "type": "local", "title": "模型评估方法"}
        }
    ]
    
    # 保存示例文档
    docs_dir = Path("./data/documents")
    docs_dir.mkdir(parents=True, exist_ok=True)
    
    for i, doc in enumerate(sample_docs):
        with open(docs_dir / f"sample_doc_{i+1}.txt", "w", encoding="utf-8") as f:
            f.write(doc["content"])
    
    # 创建示例网页URL列表
    sample_urls = [
        "https://en.wikipedia.org/wiki/Machine_learning",
        "https://en.wikipedia.org/wiki/Deep_learning",
        "https://en.wikipedia.org/wiki/Artificial_intelligence"
    ]
    
    with open("./data/web_sources.txt", "w", encoding="utf-8") as f:
        for url in sample_urls:
            f.write(url + "\n")
    
    logger.info("示例数据创建完成")


if __name__ == "__main__":
    # 创建示例数据
    create_sample_data()
    
    # 构建向量数据库
    builder = VectorStoreBuilder()
    
    # 从示例数据构建
    web_urls = [
        "https://en.wikipedia.org/wiki/Machine_learning",
        "https://en.wikipedia.org/wiki/Deep_learning"
    ]
    
    vector_store = builder.build_from_sources(web_urls=web_urls)
    print(f"向量数据库构建完成，包含 {vector_store._collection.count()} 个文档")
