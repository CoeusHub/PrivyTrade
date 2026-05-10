import os
from langchain_openai import ChatOpenAI
from langchain_community.chat_models import ChatOllama
from dotenv import load_dotenv

load_dotenv()

def get_llm():
    """
    LLM 工厂函数，根据环境变量选择云端 API 或本地 Ollama 模型
    """
    provider = os.getenv("LLM_PROVIDER", "api")  # api 或 local
    
    if provider == "local":
        # 切换到 Ollama
        model_name = os.getenv("LOCAL_MODEL_NAME", "qwen2.5:7b")
        return ChatOllama(model=model_name, temperature=0)
    else:
        # 当前用云端 API
        return ChatOpenAI(
            base_url=os.getenv("LLM_BASE_URL"),
            api_key=os.getenv("LLM_API_KEY"),
            model=os.getenv("LLM_MODEL_NAME"),
            temperature=0
        )
