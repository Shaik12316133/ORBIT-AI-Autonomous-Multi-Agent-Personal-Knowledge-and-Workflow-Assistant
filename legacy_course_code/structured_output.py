import os
import dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_core.prompts import PromptTemplate
from pydantic import BaseModel, Field

dotenv.load_dotenv()


class User(BaseModel):
    name: str = Field(description='the name of the user')
    age: int = Field(description='the age of the user')
    collections: str = Field(
        description='the movies net gross collection records of the  users films.')
    movies: list[str] = Field(description='the recent movies of the user')
    awards: str = Field(description='the awards of the user')


class Agent:
    def __init__(self):
        self.llm = ChatGroq(
            model='openai/gpt-oss-20b',
            temperature=0.1
        )

    def chat(self):
        structured_llm = self.llm.with_structured_output(
            User, method='json_schema')

        response = structured_llm.invoke(''' Allu Arjun (born 8 April 1982) is an Indian actor who works in Telugu cinema. He is one of the highest-paid actors in Indian cinema and has been featured in Forbes India's Celebrity 100 list since 2014.[1][2] Allu Arjun's accolades include a National Film Award, seven Filmfare Awards, and three Nandi Awards.[3] He is also known for his dancing abilities [4] and is popularly referred to as "Stylish Star" and "Icon Star" in the media.[5][6]

Allu Arjun made his debut in 2003 with Gangotri. He rose to prominence starring in Sukumar's cult classic Arya (2004) for which he earned a Nandi Special Jury Award.[7] He consolidated his reputation with the action films Bunny (2005) and Desamuduru (2007). In 2008, he starred in the romantic drama Parugu for which he won his first Filmfare Award for Best Actor – Telugu.[8] Allu Arjun went on to star in successful films such as Arya 2 (2009), Vedam (2010), Julayi (2012), Race Gurram (2014), S/O Satyamurthy (2015), Sarrainodu (2016), DJ: Duvvada Jagannadham (2017) and Ala Vaikunthapurramuloo (2020).[9][10][11] His performances in Vedam and in Race Gurram won him two more Filmfare Awards for Best Actor – Telugu.

He also won the Filmfare Award for Best Supporting Actor in 2015 for his portrayal of prince Gona Ganna Reddy in Rudhramadevi. Allu's highest-grossers subsequently came with the Pushpa franchise which consists of Pushpa: The Rise (2021) and its sequel Pushpa 2: The Rule (2024), the latter of which ranks among the highest-grossing Indian films of all time.[12] He received acclaim for his performance in Pushpa: The Rise, which earned him his first National Film Award for Best Actor, and fourth Filmfare Award for Best Actor – Telugu. In 2024, he was honoured with the IFFI Special Recognition for Contribution to Bharatiya Cinema Award at the 55th IFFI.[13]

Allu Arjun endorses a wide number of brands and products, and is a celebrity brand ambassador for the Pro Kabaddi League[14] and for the streaming service Aha.[15][16] Off-screen, he is married to Sneha Reddy with whom he has two children. ''')

        print(response)


def main():
    agent = Agent()
    agent.chat()


if __name__ == '__main__':
    main()
