import os
import dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_core.prompts import PromptTemplate

dotenv.load_dotenv()


class Agent:
    def __init__(self):
        self.llm = ChatGroq(
            model='openai/gpt-oss-20b',
            temperature=0.5
        )

    def chat(self):
        template = """Dear {user_name},
Thank you for showing interest in pursuing career at {brand_name}, 
but your profile has not been shortlisted."""

        prompt = PromptTemplate(
            input_variables=['uesr_name', 'brand_name'],
            template=template
        )

        result = prompt.format(user_name='Rohith', brand_name='Accenture')

        print(result)


def main():
    agent = Agent()
    agent.chat()


if __name__ == '__main__':
    main()
