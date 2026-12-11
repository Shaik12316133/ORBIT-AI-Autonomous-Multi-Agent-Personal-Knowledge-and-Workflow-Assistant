import dotenv
import os
from openai import OpenAI
import tiktoken
import time

# Load environment variables from the .env file.
# This allows us to securely access API keys without hardcoding them.
dotenv.load_dotenv()


class ChatBot:

    def __init__(self):

        # Initialize the OpenAI client with Groq API credentials.
        # The OpenAI SDK is used as a wrapper to communicate with Groq.
        self.llm = OpenAI(
            api_key=os.getenv('GROQ_API_KEY'),
            base_url='https://api.groq.com/openai/v1'
        )

        # Initialize conversation history with a system message.
        # This message defines the general behaviour of the chatbot.
        self.messages = [{
            'role': 'system',
            'content': '''answer properly'''
        }]

        # Initialize token counters to track API token consumption.
        self.total_tokens = 0
        self.input_tokens = 0
        self.output_tokens = 0

        # Initialize an iteration counter to track user interactions.
        # This counter is used to trigger summarization after every 5 interactions.
        self.iteration = 0

    def trim_messages(self, max_number=4):

        # Check whether the conversation history contains fewer messages
        # than the maximum number of messages we want to retain.
        if len(self.messages) < max_number:
            return

        # Separate system messages from user and assistant messages.
        system_messages = [m for m in self.messages if m['role'] == 'system']
        other_messages = [m for m in self.messages if m['role'] != 'system']

        # Retain only the most recent messages based on max_number.
        trimmed_messages = other_messages[-max_number:]

        # Reconstruct the conversation history by combining
        # system messages with the recently retained messages.
        self.messages = [*system_messages, *trimmed_messages]

    def summarize_messages(self):

        # Perform summarization only when the iteration count
        # is a multiple of 5 (5, 10, 15, 20, etc.).
        if self.iteration % 5 != 0:
            return

        # Separate system messages from the remaining conversation messages.
        system_messages = [m for m in self.messages if m['role'] == 'system']
        other_messages = [m for m in self.messages if m['role'] != 'system']

        # Select the first 10 messages (5 user messages and 5 assistant responses)
        # for summarization.
        # Keep all remaining messages separately.
        early_messages, last_messages = (
            other_messages[:10], other_messages[10:])

        # Send the first 10 messages to the LLM and request a summary.
        response = self.llm.chat.completions.create(
            model='openai/gpt-oss-20b',
            messages=[{
                'role': 'system',
                'content': 'Summarize these messages precisely keeping key facts and decisions'
            }, *early_messages]
        )

        # Create a new system message containing the generated summary.
        # This summary preserves important information from earlier conversations.
        summarized_message = {

            'role': 'system',
            'content': f'''This is the summary of early 5 messages
                {response.choices[0].message.content}
            '''
        }

        # Replace the original messages with:
        # 1. Existing system messages.
        # 2. The newly generated summary.
        # 3. Messages that were not included in the summarization.
        self.messages = [*system_messages, summarized_message, *last_messages]

        # Display a confirmation message after successful summarization.
        print('Summarization is successfull.')

    def bot(self, message):

        # Append the user's message to the conversation history.
        # This stores the latest user input before sending it to the LLM.
        self.messages.append({
            'role': 'user',
            'content': message
        })

        # Send the complete conversation history to the LLM.
        # stream=True enables streaming, allowing the response
        # to be received and displayed in smaller chunks.
        response = self.llm.chat.completions.create(
            model='openai/gpt-oss-20b',
            messages=self.messages,
            stream=True

        )

        # Initialize an empty string to store the complete response.
        response_text = ''

        # Iterate through the streaming response chunks.
        for chunk in response:

            # Check whether the current chunk contains choices.
            if chunk.choices:

                # Extract the newly generated content from the current chunk.
                delta = chunk.choices[0].delta.content

                # If content is available, print it immediately
                # and append it to the complete response.
                if delta:
                    print(delta, end='', flush=True)
                    response_text += delta

                    # Introduce a small delay between chunks
                    # to create a smoother typing effect.
                    time.sleep(0.05)

            # Check whether the chunk contains token usage information.
            if chunk.usage:

                # Update the total, input and output token counters.
                self.total_tokens += chunk.usage.total_tokens
                self.input_tokens += chunk.usage.prompt_tokens
                self.output_tokens += chunk.usage.completion_tokens

        # Move to the next line after displaying the complete response.
        print()

        # Append the assistant's complete response to the conversation history.
        # This maintains context for subsequent user queries.
        self.messages.append({
            'role': 'assistant',
            'content': response_text
        })

        # Call the summarization method after every assistant response.
        # The method itself checks whether 5 interactions have been completed.
        # self.trim_messages()
        self.summarize_messages()

        # Return the complete generated response.
        return response_text

    def chat(self):

        # Load the cl100k_base tokenizer to estimate the number
        # of tokens in the user's input.
        encoding = tiktoken.get_encoding('cl100k_base')

        # Continuously accept user input until the user exits.
        while True:

            # Increment the iteration counter for each input attempt.
            self.iteration += 1

            # Read the user's input, remove surrounding spaces
            # and convert the input to lowercase.
            user_input = input(
                'Ask Something(Type "q" to terminate): ').strip().lower()

            # Terminate the chatbot when the user enters 'q'.
            if user_input == 'q':
                print('Good Luck!')
                break

            # Encode the user input and calculate its token count.
            token_count = len(encoding.encode(user_input))

            # Restrict the user's input to a maximum of 10 tokens.
            if token_count > 10:
                print('Your prompt exceeded the limit, try a shorter one, please')
                continue

            # Check whether the accumulated token usage has exceeded 10,000.
            # If the condition is true, terminate the chatbot.
            if self.total_tokens > 10000:
                print(
                    'Unfortunately you exceeded the total token limit for today, come back again tomorrow')
                break

            # Pass the user's input to the bot method for processing.
            self.bot(user_input)

    def report(self):

        # Display the complete conversation history,
        # including system, user and assistant messages.
        # for message in self.messages:
        #     print(message)

        # Display the total number of tokens consumed during the session.
        print(f'Consumed Tokens: {self.total_tokens}')


def main():

    # Create an instance of the ChatBot class.
    pizza = ChatBot()

    # Start the chatbot interaction loop.
    pizza.chat()

    # Display the conversation history and token usage report
    # after the chatbot session has ended.
    pizza.report()


# Ensure that main() executes only when this file is run directly,
# and not when it is imported as a module.
if __name__ == '__main__':

    # Call the main function to start the chatbot application.
    main()
