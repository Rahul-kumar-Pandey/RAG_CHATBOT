import tempfile
from PyPDF2 import PdfReader
from langchain_huggingface import HuggingFaceEmbeddings
from sentence_transformers import SentenceTransformer
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter

model_name = "sentence-transformers/all-MiniLM-L6-v2"
embeddings = HuggingFaceEmbeddings(model_name=model_name)

def create_vector_store(uploaded_file):
    text = extract_pdf_text(uploaded_file)

    chunks = split_text(text)
    vector_store = FAISS.from_texts(
        chunks,
        embedding=embeddings
    )

    return vector_store


def extract_pdf_text(uploaded_file):
    with tempfile.NamedTemporaryFile(delete=False) as temp_file:
        temp_file.write(uploaded_file.getvalue())
        temp_file_path = temp_file.name

    reader= PdfReader(temp_file_path)
    page_text=""
    for page in reader.pages:
        text=page.extract_text()
        if text:
            page_text+=text+"\n"

    return page_text


def split_text(text, chunk_size=500, chunk_overlap=50):
    chunks = []
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )

    # Split text
    chunks = text_splitter.split_text(text)
    return chunks