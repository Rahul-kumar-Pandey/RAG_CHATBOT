import os
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace

load_dotenv()
HUGGINGFACE_API_KEY = os.getenv("HUGGINGFACE_API_KEY")


llm = HuggingFaceEndpoint(
    repo_id="deepseek-ai/DeepSeek-V4-Pro",
    task="text-generation",
    huggingfacehub_api_token=HUGGINGFACE_API_KEY,
    do_sample=False,
)
chat_model = ChatHuggingFace(llm=llm)
def callLLM(user_input, vector_store):
    context=retrieve_context(user_input, vector_store)
    prompt=f"Answer the question based on the following context:\n\n{context}\n\nQuestion: {user_input}\nAnswer:"

    response = chat_model.invoke(prompt)
    return response.content
def retrieve_context(question, vector_store):

    docs = vector_store.similarity_search(
        question,
        k=3
    )

    return "\n".join(
        [doc.page_content for doc in docs]
    )