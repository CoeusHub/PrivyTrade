from langchain_openai import ChatOpenAI
import os
from dotenv import load_dotenv

load_dotenv()

os.environ["OPENAI_API_KEY"] = os.getenv("LLM_API_KEY")
llm = ChatOpenAI(base_url=os.getenv("LLM_BASE_URL"), api_key=os.getenv("LLM_API_KEY"), model=os.getenv("LLM_MODEL_NAME"))
print(llm.invoke("你好"))