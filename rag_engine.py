from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from llm_factory import get_llm
from document_processor import get_vectorstore
import os

# 系统提示词模板
RAG_PROMPT_TEMPLATE = """你是外贸合规助手，基于提供的资料回答。无法确认时明确告知。
回答需专业简洁，涉及法规认证需注明来源文件名。

已知资料：
{context}

用户问题：
{question}

助手回答："""

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

def ask_question(query: str):
    """
    执行问答 (使用 LCEL 实现)
    """
    llm = get_llm()
    vectorstore = get_vectorstore()
    
    if not vectorstore:
        return {"answer": "知识库为空，请先上传文档。", "sources": []}
    
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    
    prompt = ChatPromptTemplate.from_template(RAG_PROMPT_TEMPLATE)
    
    # 检索相关文档
    docs = retriever.invoke(query)
    
    # 构建链
    rag_chain = (
        {"context": lambda x: format_docs(docs), "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    
    answer = rag_chain.invoke(query)
    
    sources = []
    for doc in docs:
        source_name = os.path.basename(doc.metadata.get("source", "未知来源"))
        if source_name not in sources:
            sources.append(source_name)
            
    return {
        "answer": answer,
        "sources": sources
    }
