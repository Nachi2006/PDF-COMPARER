import os
import streamlit as st
from pathlib import Path
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnablePassthrough
import tempfile

# Suppress warnings
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["LANGCHAIN_COMMUNITY_NO_PEBBLO"] = "1"

class PDFAgent:
    """
    A class to handle PDF processing and question answering using LangChain.
    This class is adapted to be stateful within a Streamlit session.
    """
    def __init__(self):
        # Initialize components once
        self.text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        self.embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        self.vector_stores = {"pdf1": None, "pdf2": None}
        self.retrievers = {"pdf1": None, "pdf2": None}
        self.qa_chain = None

    def process_pdf(self, file_path: str, pdf_id: str):
        """
        Processes a single PDF file, creates a vector store, and a retriever.
        """
        try:
            loader = PyPDFLoader(file_path)
            pages = loader.load()
            chunks = self.text_splitter.split_documents(pages)
            
            # Create FAISS vector store from the document chunks
            self.vector_stores[pdf_id] = FAISS.from_documents(chunks, embedding=self.embeddings)
            self.retrievers[pdf_id] = self.vector_stores[pdf_id].as_retriever(search_kwargs={"k": 3})
            
            # Initialize the QA chain if both PDFs are processed
            if all(self.retrievers.values()):
                self._init_qa_chain()
            
            return len(chunks)
        except Exception as e:
            st.error(f"Error processing {pdf_id}: {e}")
            return 0

    def _init_qa_chain(self):
        """
        Initializes the QA chain once both retrievers are available.
        """
        template = """Analyze both documents to answer the question. For comparisons:
        - Identify key similarities and differences.
        - Cite the source document (PDF 1 or PDF 2) for each point.
        - Provide specific examples or data from both documents to support your analysis.

        Context from PDF 1: {context1}
        Context from PDF 2: {context2}

        Question: {question}

        Answer in a clear, structured format using Markdown. Use headings, bullet points, and short paragraphs.
        Start with a direct comparison, followed by a summary.
        """
        prompt = PromptTemplate.from_template(template)
        
        # Define the LangChain Expression Language (LCEL) chain
        self.qa_chain = (
            RunnableParallel({
                "context1": self.retrievers["pdf1"],
                "context2": self.retrievers["pdf2"],
                "question": RunnablePassthrough()
            })
            | prompt
            | ChatGroq(
                model_name="openai/gpt-oss-120b", # Using a recommended model for Groq
                temperature=0.2,
                api_key=os.getenv("GROQ_API_KEY")
            )
            | StrOutputParser()
        )

    def ask_question(self, question: str) -> str:
        """
        Asks a question to the initialized QA chain.
        """
        if not self.qa_chain:
            return "Please process both PDFs before asking a question."
        try:
            # Use the synchronous 'invoke' method for Streamlit
            return self.qa_chain.invoke(question)
        except Exception as e:
            return f"Error during question processing: {e}"

# --- Streamlit App UI ---

st.set_page_config(page_title="PDF Document Comparison Tool", layout="wide")
st.title("📄 PDF Document Comparison Tool")

# Initialize the PDFAgent in Streamlit's session state
if 'agent' not in st.session_state:
    st.session_state.agent = PDFAgent()

# --- Sidebar for Setup and PDF Upload ---
with st.sidebar:
    st.header("Setup")
    
    # Input for Groq API Key
    groq_api_key = st.text_input("Enter your Groq API Key", type="password")
    if groq_api_key:
        os.environ["GROQ_API_KEY"] = groq_api_key
    
    st.header("Upload Documents")
    pdf1_file = st.file_uploader("Upload PDF 1", type="pdf", key="pdf1")
    pdf2_file = st.file_uploader("Upload PDF 2", type="pdf", key="pdf2")

    if st.button("Process Documents"):
        if not groq_api_key:
            st.warning("Please enter your Groq API Key.")
        elif pdf1_file and pdf2_file:
            with st.spinner("Processing documents... This may take a moment."):
                # Use temp files to handle uploaded PDF data
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmpfile1:
                    tmpfile1.write(pdf1_file.getvalue())
                    pdf1_path = tmpfile1.name

                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmpfile2:
                    tmpfile2.write(pdf2_file.getvalue())
                    pdf2_path = tmpfile2.name

                # Process each PDF
                chunks1 = st.session_state.agent.process_pdf(pdf1_path, "pdf1")
                chunks2 = st.session_state.agent.process_pdf(pdf2_path, "pdf2")

                # Clean up temp files
                os.unlink(pdf1_path)
                os.unlink(pdf2_path)
                
                if chunks1 > 0 and chunks2 > 0:
                    st.success(f"PDF 1 processed into {chunks1} chunks.")
                    st.success(f"PDF 2 processed into {chunks2} chunks.")
                    st.info("Ready to answer questions!")
                    st.session_state.processed = True
                else:
                    st.error("Failed to process one or both PDFs. Please check the files and try again.")
                    st.session_state.processed = False
        else:
            st.warning("Please upload both PDF documents.")

# --- Main Area for Q&A ---
if st.session_state.get("processed", False):
    st.header("Ask a Question")
    
    # Pre-defined question buttons for user convenience
    st.markdown("**Example Questions:**")
    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("Summarize the key differences between the two documents."):
            st.session_state.question = "Summarize the key differences between the two documents."
    with col2:
        if st.button("What are the main similarities in their conclusions?"):
            st.session_state.question = "What are the main similarities in their conclusions?"
    with col3:
        if st.button("Compare the main arguments or data presented in both."):
            st.session_state.question = "Compare the main arguments or data presented in both."

    # Text input for custom questions
    question = st.text_input(
        "Or, enter your own question:", 
        value=st.session_state.get("question", ""),
        key="question_input"
    )

    if st.button("Get Answer"):
        if question:
            with st.spinner("Finding an answer..."):
                answer = st.session_state.agent.ask_question(question)
                st.markdown("### Answer")
                st.markdown(answer, unsafe_allow_html=True)
        else:
            st.warning("Please enter a question.")
else:
    st.info("Please upload and process two PDF documents using the sidebar to begin.")