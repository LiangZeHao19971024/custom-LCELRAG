"""
提示词模板模块
包含自定义RAG提示词模板和从LangChain Hub获取的模板
"""

from typing import Dict, Any
from langchain.prompts import PromptTemplate
from langchain_hub import pull
import logging

logger = logging.getLogger(__name__)


class PromptTemplates:
    """提示词模板集合"""
    
    @staticmethod
    def get_custom_rag_prompt() -> PromptTemplate:
        """
        获取自定义RAG提示词模板
        
        Returns:
            自定义RAG提示词模板
        """
        template = """你是一个专业的AI助手，请基于以下上下文信息回答用户的问题。

上下文信息：
{context}

用户问题：{question}

请遵循以下要求：
1. 只基于提供的上下文信息回答问题
2. 如果上下文中没有相关信息，请明确说明无法回答
3. 回答要准确、简洁、有条理
4. 使用中文回答

回答："""

        return PromptTemplate(
            input_variables=["context", "question"],
            template=template
        )
    
    @staticmethod
    def get_detailed_rag_prompt() -> PromptTemplate:
        """
        获取详细的RAG提示词模板
        
        Returns:
            详细RAG提示词模板
        """
        template = """你是一个知识渊博的AI助手，专门帮助用户解答问题。

请基于以下提供的上下文信息，为用户提供详细、准确的回答。

上下文信息：
{context}

用户问题：{question}

回答要求：
1. 仔细分析上下文信息，提取与问题相关的关键内容
2. 提供结构化的回答，包含主要观点和支撑细节
3. 如果上下文信息不足，请说明需要补充哪些信息
4. 使用清晰、易懂的语言，避免过于技术化的表达
5. 如果问题涉及多个方面，请分点说明
6. 确保回答的准确性和完整性

请开始回答："""

        return PromptTemplate(
            input_variables=["context", "question"],
            template=template
        )
    
    @staticmethod
    def get_concise_rag_prompt() -> PromptTemplate:
        """
        获取简洁的RAG提示词模板
        
        Returns:
            简洁RAG提示词模板
        """
        template = """基于以下上下文信息，简洁地回答用户问题：

上下文：{context}

问题：{question}

要求：回答要简洁明了，直接切中要点。"""

        return PromptTemplate(
            input_variables=["context", "question"],
            template=template
        )
    
    @staticmethod
    def get_analytical_rag_prompt() -> PromptTemplate:
        """
        获取分析型RAG提示词模板
        
        Returns:
            分析型RAG提示词模板
        """
        template = """你是一个分析专家，请基于提供的上下文信息对用户问题进行深入分析。

上下文信息：
{context}

分析问题：{question}

请进行以下分析：
1. 问题识别：明确问题的核心要点
2. 信息提取：从上下文中提取相关信息
3. 逻辑分析：分析信息之间的逻辑关系
4. 结论总结：基于分析给出结论
5. 建议提供：如有必要，提供相关建议

请开始分析："""

        return PromptTemplate(
            input_variables=["context", "question"],
            template=template
        )
    
    @staticmethod
    async def get_hub_rag_prompt() -> PromptTemplate:
        """
        从LangChain Hub获取RAG提示词模板
        
        Returns:
            从Hub获取的RAG提示词模板
        """
        try:
            # 尝试从Hub获取RAG提示词模板
            hub_prompt = await pull("rlm/rag-prompt")
            logger.info("成功从LangChain Hub获取RAG提示词模板")
            return hub_prompt
        except Exception as e:
            logger.warning(f"从Hub获取提示词模板失败: {str(e)}")
            logger.info("使用备用自定义模板")
            return PromptTemplates.get_custom_rag_prompt()
    
    @staticmethod
    def get_evaluation_prompt() -> PromptTemplate:
        """
        获取评估提示词模板
        
        Returns:
            评估提示词模板
        """
        template = """请评估以下回答的质量，基于给定的问题和上下文信息。

问题：{question}

上下文信息：{context}

生成的回答：{answer}

请从以下维度进行评估（1-10分，10分为最高分）：

1. 相关性（Relevance）：回答是否与问题相关
2. 准确性（Accuracy）：回答是否准确，是否基于上下文信息
3. 完整性（Completeness）：回答是否完整地解决了问题
4. 流畅性（Fluency）：回答是否流畅自然
5. 有用性（Usefulness）：回答是否对用户有用

请给出每个维度的评分和简要说明：

相关性：__/10
说明：___

准确性：__/10
说明：___

完整性：__/10
说明：___

流畅性：__/10
说明：___

有用性：__/10
说明：___

总体评价："""

        return PromptTemplate(
            input_variables=["question", "context", "answer"],
            template=template
        )
    
    @staticmethod
    def get_all_templates() -> Dict[str, PromptTemplate]:
        """
        获取所有提示词模板
        
        Returns:
            所有提示词模板的字典
        """
        return {
            "custom": PromptTemplates.get_custom_rag_prompt(),
            "detailed": PromptTemplates.get_detailed_rag_prompt(),
            "concise": PromptTemplates.get_concise_rag_prompt(),
            "analytical": PromptTemplates.get_analytical_rag_prompt(),
            "evaluation": PromptTemplates.get_evaluation_prompt()
        }


class PromptTemplateManager:
    """提示词模板管理器"""
    
    def __init__(self):
        """初始化模板管理器"""
        self.templates = PromptTemplates.get_all_templates()
        self.hub_template = None
    
    async def load_hub_template(self):
        """加载Hub模板"""
        try:
            self.hub_template = await PromptTemplates.get_hub_rag_prompt()
            self.templates["hub"] = self.hub_template
            logger.info("Hub模板加载成功")
        except Exception as e:
            logger.error(f"Hub模板加载失败: {str(e)}")
    
    def get_template(self, template_name: str) -> PromptTemplate:
        """
        获取指定名称的模板
        
        Args:
            template_name: 模板名称
            
        Returns:
            提示词模板
        """
        if template_name in self.templates:
            return self.templates[template_name]
        else:
            logger.warning(f"模板 {template_name} 不存在，使用默认模板")
            return self.templates["custom"]
    
    def list_templates(self) -> list:
        """
        列出所有可用的模板
        
        Returns:
            模板名称列表
        """
        return list(self.templates.keys())
    
    def compare_templates(self, template_names: list = None) -> Dict[str, str]:
        """
        比较不同模板的内容
        
        Args:
            template_names: 要比较的模板名称列表
            
        Returns:
            模板内容比较结果
        """
        if template_names is None:
            template_names = ["custom", "detailed", "concise", "analytical"]
        
        comparison = {}
        for name in template_names:
            if name in self.templates:
                template = self.templates[name]
                comparison[name] = template.template
        
        return comparison


# 示例用法
if __name__ == "__main__":
    import asyncio
    
    async def test_templates():
        # 创建模板管理器
        manager = PromptTemplateManager()
        
        # 加载Hub模板
        await manager.load_hub_template()
        
        # 列出所有模板
        print("可用模板:", manager.list_templates())
        
        # 获取自定义模板
        custom_template = manager.get_template("custom")
        print("\n自定义模板:")
        print(custom_template.template)
        
        # 比较模板
        comparison = manager.compare_templates(["custom", "detailed", "concise"])
        for name, content in comparison.items():
            print(f"\n{name} 模板:")
            print(content[:200] + "..." if len(content) > 200 else content)
    
    # 运行测试
    asyncio.run(test_templates())
