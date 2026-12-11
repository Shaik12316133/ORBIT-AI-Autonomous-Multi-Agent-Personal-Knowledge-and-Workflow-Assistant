import dotenv
import os
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, AIMessage, HumanMessage
from langchain.agents import create_agent
from langgraph.checkpoint.postgres import PostgresSaver
import uuid

dotenv.load_dotenv()


class Agent:
    def __init__(self, checkpointer):
        self.llm = ChatGroq(model='openai/gpt-oss-20b',
                            temperature=0.5
                            )

        self.agent = create_agent(
            model=self.llm,
            tools=[],
            system_prompt='Give meaningful and brief answers.',
            checkpointer=checkpointer
        )

    def chat_loop(self):

        active_session = 'session_1'

        while True:
            user_input = input(
                f'''({active_session})Ask Something (Type "q" to terminate or type "ch" to change session): '''.strip()
            )

            if user_input == 'q':
                print('Good Luck!')
                break

            if user_input == 'ch':
                active_session = 'session_2' if active_session == 'session_1' else 'session_1'
                print('Done')
                continue

            config = {
                'configurable': {
                    'thread_id': active_session
                }
            }

            response = self.agent.invoke(
                {'messages': [HumanMessage(content=user_input)]},
                config=config
            )

            print(response['messages'][-1].content)

        config_history = {
            'configurable': {
                'thread_id': 'session_1'
            }
        }

        state = self.agent.get_state(config_history)
        print(state.values['messages'])


def main():
    print(str(uuid.uuid4()))
    return

    db_url = os.environ['DATABASE_URL']

    with PostgresSaver.from_conn_string(db_url) as checkpointer:
        checkpointer.setup()

        agent = Agent(checkpointer)
        agent.chat_loop()


if __name__ == '__main__':
    main()
