# RAG系统使用说明

## 项目概述

这是一个完整的RAG（检索增强生成）系统，支持从线上文档和离线文件构建向量数据库，使用LCEL（LangChain Expression Language）构建RAG链，并提供多种提示词模板的对比测试。

## 功能特性

- 🔍 **多源数据支持**: 支持网页、PDF、Word文档、文本文件
- 🧠 **智能检索**: 基于语义相似度的文档检索
- 🔗 **LCEL链**: 使用LangChain Expression Language构建RAG链
- 📊 **性能评估**: 召回率、精确率、F1分数等指标评估
- 🎯 **模板对比**: 多种提示词模板的性能对比
- 📈 **可视化**: 自动生成评估图表和报告

## 快速开始

### 1. 环境准备

```bash
# 安装依赖
pip install -r requirements.txt

# 设置OpenAI API密钥
export OPENAI_API_KEY=your_api_key_here
```

### 2. 运行简化测试

```bash
# 快速验证系统功能
python test_simple.py
```

### 3. 运行完整测试

```bash
# 运行完整的RAG系统测试
python main.py
```

## 详细使用说明

### 数据准备

#### 线上文档
在 `main.py` 中修改 `web_urls` 列表：

```python
web_urls = [
    "https://en.wikipedia.org/wiki/Machine_learning",
    "https://en.wikipedia.org/wiki/Deep_learning",
    "https://your-custom-url.com"
]
```

#### 离线文档
将文档放入 `data/documents/` 目录，支持格式：
- PDF文件 (`.pdf`)
- Word文档 (`.docx`)
- 文本文件 (`.txt`)

### 自定义测试问题

编辑 `tests/test_questions.txt` 文件：

```
# RAG系统测试问题

## 问题1：基础概念
什么是机器学习？请详细解释机器学习的基本概念、类型和应用领域。

## 问题2：技术对比
深度学习与传统机器学习的主要区别是什么？

## 问题3：评估方法
如何评估机器学习模型的性能？
```

### 提示词模板

系统内置了4种提示词模板：

1. **custom**: 自定义模板 - 简洁专业
2. **detailed**: 详细模板 - 结构化的详细回答
3. **concise**: 简洁模板 - 直接切中要点
4. **analytical**: 分析模板 - 深入分析型回答

### 评估指标

系统会自动计算以下指标：

- **召回率 (Recall)**: 检索到的相关文档比例
- **精确率 (Precision)**: 检索结果的相关性
- **F1分数**: 召回率和精确率的调和平均
- **质量分数**: 基于LLM评估的回答质量

## 输出结果

运行完成后，结果保存在 `results/` 目录：

```
results/
├── test_results.json              # 详细测试结果
├── evaluation_results.json        # 评估结果
├── evaluation_report.json         # 评估报告
├── evaluation_report_summary.txt  # 评估摘要
├── quality_distribution.png       # 质量分数分布图
├── retrieval_performance.png      # 检索性能散点图
└── template_comparison.png        # 模板性能对比图
```

## 自定义配置

### 修改嵌入模型

在 `src/vector_store.py` 中修改：

```python
builder = VectorStoreBuilder(embedding_model="sentence-transformers/all-MiniLM-L6-v2")
```

### 修改语言模型

在 `main.py` 中修改：

```python
await rag_system.setup(model_name="gpt-4")
```

### 自定义提示词模板

在 `src/prompts.py` 中添加新模板：

```python
@staticmethod
def get_custom_template() -> PromptTemplate:
    template = """你的自定义模板内容
    {context}
    {question}
    """
    return PromptTemplate(input_variables=["context", "question"], template=template)
```

## 故障排除

### 常见问题

1. **OpenAI API密钥错误**
   ```
   错误: 未设置OPENAI_API_KEY环境变量
   解决: export OPENAI_API_KEY=your_api_key_here
   ```

2. **依赖包安装失败**
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

3. **向量数据库构建失败**
   - 检查网络连接
   - 确认文档格式支持
   - 查看日志输出

4. **内存不足**
   - 减少文档数量
   - 使用更小的嵌入模型
   - 增加系统内存

### 调试模式

启用详细日志：

```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

## 扩展功能

### 添加新的文档加载器

在 `src/vector_store.py` 中添加：

```python
from langchain_community.document_loaders import YourCustomLoader

# 在loaders字典中添加
loaders = {
    "*.your_format": YourCustomLoader,
    # ... 其他加载器
}
```

### 添加新的评估指标

在 `src/evaluation.py` 中添加：

```python
def calculate_custom_metric(self, result):
    # 实现自定义评估逻辑
    return score
```

### 集成其他向量数据库

修改 `src/vector_store.py` 中的 `create_vector_store` 方法：

```python
# 使用其他向量数据库
from langchain_community.vectorstores import Pinecone, Weaviate

vector_store = Pinecone.from_documents(documents, embeddings)
```

## 性能优化

### 提高检索速度

1. 使用更快的嵌入模型
2. 减少检索文档数量
3. 使用GPU加速

### 提高回答质量

1. 调整提示词模板
2. 增加上下文长度
3. 使用更强大的语言模型

### 内存优化

1. 分批处理文档
2. 使用流式处理
3. 定期清理缓存

## 贡献指南

欢迎提交Issue和Pull Request来改进项目！

## 许可证

MIT License
