import dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, AIMessage, HumanMessage
from langchain.agents import create_agent
from langchain_tavily import TavilySearch

dotenv.load_dotenv()


def get_weather(city: str) -> dict:
    '''get the current weather of the city.
    Arg:
        city : the name of the city.
    '''
    print('called')
    return {'city': city, 'weather': 'sunny, 22C'}


search_tool = TavilySearch(max_results=2)


class Agent:
    def __init__(self):
        self.llm = ChatGroq(model='openai/gpt-oss-20b',
                            temperature=0.5
                            )

        self.messages = [
            SystemMessage(
                'Give short answers. Use the provided tools when you dont have the latest information till date.')
        ]

        self.agent = create_agent(
            model=self.llm,
            tools=[get_weather, search_tool]
        )

    def chat_loop(self):
        while True:
            # Read the user's input, remove surrounding spaces
            # and convert the input to lowercase.
            user_input = input(
                'Ask Something(Type "q" to terminate): ').strip().lower()
            # Terminate the chatbot when the user enters 'q'.
            if user_input == 'q':
                print('Good Luck!')
                break
            self.messages.append(HumanMessage(user_input))
            response = self.agent.invoke({'messages': self.messages})
            self.messages.append(response['messages'][-1])

            print(response['messages'][-1].content)


def main():
    agent = Agent()
    agent.chat_loop()


if __name__ == '__main__':
    main()
