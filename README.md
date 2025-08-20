# RAG 向量数据库项目

这是一个基于LangChain的RAG（检索增强生成）项目，支持从线上文档和离线文件构建向量数据库，并使用LCEL（LangChain Expression Language）构建RAG链。

## 功能特性

- 🔍 **多源数据支持**: 支持从网页、PDF、Word文档等构建向量数据库
- 🧠 **智能检索**: 使用语义搜索进行文档检索
- 🔗 **LCEL链**: 使用LangChain Expression Language构建RAG链
- 📊 **性能评估**: 对比不同提示词模板的召回率和生成质量
- 🎯 **测试框架**: 内置问题测试和评估系统

## 项目结构

```
├── data/                   # 数据文件夹
│   ├── documents/         # 离线文档
│   └── web_sources.txt    # 线上文档URL列表
├── src/                   # 源代码
│   ├── vector_store.py    # 向量数据库构建
│   ├── rag_chain.py       # RAG链实现
│   ├── prompts.py         # 提示词模板
│   └── evaluation.py      # 评估模块
├── tests/                 # 测试文件
│   └── test_questions.txt # 测试问题
├── results/               # 结果输出
├── requirements.txt       # 依赖包
└── main.py               # 主程序
```

## 安装和使用

1. 安装依赖：
```bash
pip install -r requirements.txt
```

2. 配置环境变量：
```bash
cp .env.example .env
# 编辑.env文件，添加你的OpenAI API密钥
```

3. 运行项目：
```bash
python main.py
```

## 使用示例

```python
from src.vector_store import VectorStoreBuilder
from src.rag_chain import RAGChain
from src.evaluation import Evaluator

# 构建向量数据库
builder = VectorStoreBuilder()
vector_store = builder.build_from_sources()

# 创建RAG链
rag_chain = RAGChain(vector_store)

# 测试问题
questions = ["什么是机器学习？", "深度学习与传统机器学习的区别？", "如何评估模型性能？"]
results = rag_chain.batch_query(questions)

# 评估性能
evaluator = Evaluator()
evaluator.evaluate(questions, results)
```
