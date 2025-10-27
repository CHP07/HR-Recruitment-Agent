import os
from dotenv import load_dotenv
from getpass import getpass
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import RetrievalQA
from langchain_community.document_loaders import TextLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain.tools import tool
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import AIMessage, HumanMessage

# --- 1. SET UP THE ENVIRONMENT AND TOOLS ---

# Load API key from a .env file or prompt the user
load_dotenv()
if not os.environ.get("GOOGLE_API_KEY"):
    os.environ["GOOGLE_API_KEY"] = getpass("Enter your Google API Key: ")

# A function to create our resume knowledge base
def create_resume_knowledge_base():
    
    # Load the resume document
    loader = TextLoader("resumes.txt")
    documents = loader.load()

    # Split the document into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len
    )
    docs = text_splitter.split_documents(documents)

    # Create embeddings and build the vector store
    print("Building resume knowledge base... This may take a moment.")
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vector_store = FAISS.from_documents(docs, embeddings)
    print("Resume knowledge base created successfully!")
    return vector_store.as_retriever()

# We'll make this a "tool" that our agent can use
@tool
def find_best_candidate(query: str) -> str:
    """
    Searches the resume database for the best candidate that matches the query.
    Returns the candidate's profile as a text string.
    """
    retriever = create_resume_knowledge_base()
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        return_source_documents=False  # We just want the final answer here
    )
    result = qa_chain({"query": query})
    return result['result']

# --- 2. DEFINE THE AGENT'S "BRAIN" ---

# Define the model to use as the agent's brain
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)

# Define the tools available to the agent
tools = [find_best_candidate]

# Define the prompt that guides the agent's behavior
prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful HR Recruitment Assistant. Your primary goal is to "
            "match candidates with job descriptions. You have access to a tool "
            "to search a resume database. Only use the tool if the question "
            "is about finding a candidate. If you cannot find a suitable candidate, "
            "say 'I could not find a suitable candidate for this role.' "
            "Always be polite and professional."
        ),
        ("human", "{input}"),
        ("placeholder", "{agent_scratchpad}"),
    ]
)

# Create the agent
agent = create_tool_calling_agent(llm, tools, prompt)

# Create an executor to run the agent
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

# --- 3. RUN THE AGENT ---

if __name__ == "__main__":
    job_description_file = "job_description.txt"
    try:
        with open(job_description_file, 'r') as f:
            job_description = f.read()

        print("HR Recruitment Agent is running...")
        print("Job Description:")
        print(job_description)
        print("\n--- Agent's Decision Process ---")
        
        # The agent's task is to find the best candidate for the job
        response = agent_executor.invoke({"input": f"Find the best candidate for the following role: {job_description}"})

        print("\n--- Final Answer ---")
        print(response["output"])

    except FileNotFoundError:
        print(f"Error: The file {job_description_file} was not found.")
    except Exception as e:
        print(f"An error occurred: {e}")
