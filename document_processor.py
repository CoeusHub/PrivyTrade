import os
from langchain_community.document_loaders import PyPDFLoader, TextLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_community.vectorstores import Chroma
from dotenv import load_dotenv

load_dotenv()

# 配置
DB_DIR = "data/chroma_db"
EMBED_MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"

def get_embeddings():
    """获取 Embedding 模型，根据配置选择本地或云端"""
    provider = os.getenv("EMBEDDING_PROVIDER", "local")
    
    if provider == "api":
        # 使用 DashScope 官方 Embedding (云端)
        return DashScopeEmbeddings(
            model="text-embedding-v2",
            dashscope_api_key=os.getenv("LLM_API_KEY")
        )
    else:
        try:
            # 尝试本地模型
            return HuggingFaceEmbeddings(
                model_name=EMBED_MODEL_NAME,
                model_kwargs={'device': 'cpu'},
                encode_kwargs={'normalize_embeddings': False}
            )
        except Exception as e:
            print(f"本地 Embedding 加载失败，切换至云端 DashScope API: {e}")
            return DashScopeEmbeddings(
                model="text-embedding-v2",
                dashscope_api_key=os.getenv("LLM_API_KEY")
            )

def process_documents(file_path: str):
    """
    处理单个文档并存入向量库
    """
    if file_path.endswith('.pdf'):
        loader = PyPDFLoader(file_path)
    elif file_path.endswith('.txt'):
        loader = TextLoader(file_path, encoding='utf-8')
    else:
        raise ValueError("不支持的文件格式，仅支持 PDF 和 TXT")

    documents = loader.load()
    
    # 分块
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", "。", "！", "？", " ", ""]
    )
    splits = text_splitter.split_documents(documents)
    
    # 存入 ChromaDB
    vectorstore = Chroma.from_documents(
        documents=splits,
        embedding=get_embeddings(),
        persist_directory=DB_DIR
    )
    return vectorstore

def get_vectorstore():
    """获取已有的向量库"""
    if os.path.exists(DB_DIR):
        return Chroma(
            persist_directory=DB_DIR,
            embedding_function=get_embeddings()
        )
    return None
