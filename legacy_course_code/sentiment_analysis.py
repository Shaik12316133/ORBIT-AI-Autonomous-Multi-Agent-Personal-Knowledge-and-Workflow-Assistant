
import dotenv  # Loads environment variables from the .env file
import os  # Provides access to environment variables
from transformers import pipeline  # Provides pretrained NLP models and pipelines
from openai import OpenAI  # Imports OpenAI API client

dotenv.load_dotenv()  # Loads API keys and environment variables


# Analyzer class handles text classification and analysis
class Analyzer:

    # Constructor: Initializes the classification model and instructions
    def __init__(self):

        # Loads a pretrained zero-shot classification model
        self.classifer = pipeline(
            "zero-shot-classification", model="typeform/distilbert-base-uncased-mnli")

        # Stores system instructions and example conversations
        self.messages = [
            {
                'role': 'system',
                'content': '''You are a Professional Sentiment and Emotion Analyst. Your goal is to classify the user responses
                into different classes like Positive, negative and Neutral.'''
            },

            # Example 1: Positive sentiment
            {
                'role': 'user',
                'content': 'I absolutely loved this restaurant!'
            },
            {
                'role': 'assistant',
                'content': 'Positive'
            },

            # Example 2: Negative sentiment
            {
                'role': 'user',
                'content': 'The wait time was too long..'
            },
            {
                'role': 'assistant',
                'content': 'Negative'
            },

            # Example 3: Neutral sentiment
            {
                'role': 'user',
                'content': 'It was an average experience, nothing special'
            },
            {
                'role': 'assistant',
                'content': 'Neutral'
            }
        ]

    # Analyzes the given text and classifies it into suitable categories
    def sentiment_analysis(self, text):

        # Defines the possible classification labels
        labels = ['Finance', 'Health', 'Sports']

        # Passes the input text and candidate labels to the classifier
        result = self.classifer(text, candidate_labels=labels)

        # Returns the classification result with labels and confidence scores
        return result


# Main function: Starts the text classification program
def main():

    # Creates an Analyzer object and initializes the model
    analyzer = Analyzer()

    # Analyzes the sentiment/category of the given sentence
    sentiment = analyzer.sentiment_analysis(
        'Today there was peak fall in the stocks price of the company.')

    # Displays the classification result
    print(sentiment)


# Runs main() only when this file is executed directly
if __name__ == '__main__':
    main()
