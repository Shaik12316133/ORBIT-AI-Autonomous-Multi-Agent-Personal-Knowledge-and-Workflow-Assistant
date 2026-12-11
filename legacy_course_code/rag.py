import dotenv
import os
from pypdf import PdfReader
import hashlib
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from openai import OpenAI

# Load environment variables from the .env file.
dotenv.load_dotenv()

# Initialize the Groq API client using the OpenAI-compatible endpoint.
client = OpenAI(
    api_key=os.getenv('GROQ_API_KEY'),
    base_url='https://api.groq.com/openai/v1'
)

# Load a pre-trained embedding model to convert text into numerical vectors.
# Normalization helps make cosine similarity comparisons consistent.
model = HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2',
                              encode_kwargs={'normalize_embeddings': True})

# Initialize ChromaDB as the persistent vector database.
# Documents and their embeddings are stored in the './chroma' directory.
vectorstore = Chroma(
    collection_name='medical_data',
    embedding_function=model,
    persist_directory='./chroma',
    collection_metadata={'hnsw:space': 'cosine'}
)


# Generates an answer using the retrieved document chunks as context.
def llm(query, context):

    # System prompt defines the LLM's role and restricts answers to the provided sources.
    system_prompt = f"""You are a medical information assistant. Answer the user's question using ONLY the provided source documents.
            Rules you must follow:
            1. Base your answer ONLY on the provided sources. Do not use outside knowledge.
            2. If the sources don't contain enough information to answer, say exactly:
            "I don't have enough information to answer this question."
            3. Cite sources using [Source N] notation whenever you use information from them.
            4. If sources contradict each other, mention the contradiction.
            5. Be concise. Answer in 3-5 sentences unless the question requires more detail.
            6. Never speculate or make assumptions beyond what the sources say.

            Sources:

            {context}"""

    # Prepare the system instructions and user's question in chat format.
    messages = [
        {'role': 'system', 'content': system_prompt},
        {'role': 'user', 'content': query}
    ]

    # Send the prompt and retrieved context to the Groq-hosted LLM.
    response = client.chat.completions.create(
        model='openai/gpt-oss-20b',
        temperature=0.7,
        messages=messages)

    # Extract and return the generated response.
    return response.choices[0].message.content


# Generate unique IDs for document chunks using their content hashes.
def generate_ids(docs):
    return [hashlib.md5(doc.page_content.encode()).hexdigest() for doc in docs]


# Read a PDF file and convert each page into a LangChain Document object.
def read_pdf_file(file_name):
    docs = []

    reader = PdfReader(file_name)

    # Extract text page by page and attach source and page-number metadata.
    for i, page in enumerate(reader.pages):
        doc = Document(page_content=page.extract_text() or '',
                       metadata={'source': file_name, 'page': i + 1})

        docs.append(doc)

    return docs


# Main function that handles document processing, retrieval, and question answering.
def main():

    # Step 1: Load the PDF and extract its text.
    docs = read_pdf_file('symptoms.pdf')

    # Step 2: Split the extracted text into smaller, overlapping chunks.
    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=110, chunk_overlap=10)

    chunks = splitter.split_documents(docs)

    # Step 3: Generate IDs and store the document chunks in ChromaDB.
    ids = generate_ids(chunks)

    vectorstore.add_documents(chunks, ids=ids)

    # Step 4: Start an interactive question-answering loop.
    while True:

        # Read the user's input, remove surrounding spaces
        # and convert the input to lowercase.
        user_input = input(
            'Ask Something(Type "q" to terminate): ').strip().lower()

        # Terminate the chatbot when the user enters 'q'.
        if user_input == 'q':
            print('Good Luck!')
            break

        # Step 5: Retrieve the top 3 document chunks most relevant to the query.
        # Each result contains the document and its retrieval distance score.
        retrieved_chunks = vectorstore.similarity_search_with_score(
            user_input, k=3)

        parts = []

        # Step 6: Format the retrieved chunks with source, page, and score details.
        # This formatted content will be passed to the LLM as context.
        for i, (doc, score) in enumerate(retrieved_chunks):
            parts.append(
                f'[source {i+1} | Page {doc.metadata.get('page', '?')} | Retrieval score {score:.3f} \n {doc.page_content} ]')

        context = '\n\n-------\n\n'.join(parts)

        # Step 7: Generate an answer using the user's query and retrieved context.
        print(llm(user_input, context))

        # Step 8: Display the retrieved chunks and their metadata for inspection.
        for i, chunk in enumerate(retrieved_chunks):
            print(f'---- chunk {i} ---- \n')
            print(f'Score: {chunk[1]:.3f}')
            print(f'Metadata: source: {chunk[0].metadata['source']}')
            print(f'page: {chunk[0].metadata['page']}')
            print(f'{chunk[0].page_content[:200]}\n')


# Entry point: execute the main function when this Python file runs directly.
if __name__ == '__main__':
    main()
