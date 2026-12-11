import dotenv
from typing import TypedDict
from langchain_groq import ChatGroq
from langgraph.graph import START, END, StateGraph

dotenv.load_dotenv()


class Content(TypedDict):
    topic: str
    draft: str
    score: int
    feedback: str
    revesion_count: int
