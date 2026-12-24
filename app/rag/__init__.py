from langchain_milvus import BM25BuiltInFunction, Milvus
from langchain_ollama import OllamaEmbeddings
from langchain_openai import OpenAIEmbeddings

from app.core.config import settings
from app.rag.pipeline import RAGPipeline
from app.rag.retriever import ParentChunkRetriever


# 1.初始化向量模型
_embeddings = OpenAIEmbeddings(
    model="qwen3.7-text-embedding-flash",
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    api_key=settings.llm.dashscope_api_key,  # 或从环境变量读取
    dimensions=1024,
    chunk_size=10,  # 关键：限制每批最多 10 条，低于百炼上限 20
    check_embedding_ctx_length=False,  # 避免对 Qwen 模型做 OpenAI 特有的 token 检查
)

# 2.初始化VectorStore
_vector_store = Milvus(
    embedding_function=_embeddings,
    collection_name="insurance_collection",
    builtin_function=BM25BuiltInFunction(
        analyzer_params={"type": "chinese"}
    ),
    vector_field=["dense", "sparse"],
    connection_args={"uri": settings.rag.milvus_url, "token": "",},
    auto_id=True,
)

# 3.创建模块级Pipeline和Retriever
pipeline = RAGPipeline(_vector_store)
retriever = ParentChunkRetriever(_vector_store)


def close_rag() -> None:
    """关闭RAG组件"""
    pipeline.close()
    _vector_store.client.close()

__all__ = ['pipeline', 'retriever', 'close_rag']