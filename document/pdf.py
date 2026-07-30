from langchain_community.document_loaders import PyPDFLoader
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter

from dotenv import load_dotenv

load_dotenv()


loader = PyPDFLoader("document/GRU.pdf")  
docs = loader.load()
splitter=RecursiveCharacterTextSplitter(chunk_size=1000,chunk_overlap=200)
chunks=splitter.split_documents(docs)







template = ChatPromptTemplate.from_messages(
    [
        ("system", "You are an AI that summarizes the given PDF."),
        ("human", "{data}")
    ]
)

model = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.3
)


prompt = template.format_messages(data=pdf_text)


response = model.invoke(prompt)

print(response.content)