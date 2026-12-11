
# Imports SentenceTransformer for generating text embeddings
# Imports util for calculating similarity and performing semantic searches
from sentence_transformers import SentenceTransformer, util

# Imports dotenv to load environment variables
import dotenv


# 1. Loads environment variables from the .env file
dotenv.load_dotenv()


# Loads a pretrained Sentence Transformer model
# all-MiniLM-L6-v2 converts sentences into numerical embeddings
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


# Finds the sentence that is most semantically similar to the given query
def find_closest(query, sentences):

    # Converts all input sentences into numerical embeddings
    embeddings = model.encode(sentences)

    # Converts the user query into a numerical embedding
    query_embeddings = model.encode(query)

    # Stores the index of the closest matching sentence
    closest_index = 0

    # Stores the highest similarity score found so far
    closest_score = -1

    # Iterates through each sentence embedding
    for index, vector in enumerate(embeddings):

        # Calculates cosine similarity between the sentence and query embeddings
        similarity = util.cos_sim(vector, query_embeddings).item()

        # Checks whether the current sentence has a higher similarity score
        if similarity > closest_score:

            # Updates the index of the closest matching sentence
            closest_index = index

            # Updates the highest similarity score
            closest_score = similarity

    # Returns the sentence with the highest similarity score
    return sentences[closest_index]


# Main function: Executes the semantic search operations
def main():

    # Collection of sentences to search through
    sentences = [
        "That is a happy person",
        "That is a happy dog",
        "That is a very happy person",
        "Today is a sunny day",
    ]

    # User query that will be compared with the stored sentences
    query = 'I have a well behaving pet.'

    # Converts all sentences into numerical embeddings
    embeddings = model.encode(sentences)

    # Converts the query into a numerical embedding
    query_embeddings = model.encode(query)

    # Finds the top 2 most semantically similar sentences
    results = util.semantic_search(query_embeddings, embeddings, top_k=2)

    # Displays the matching sentences and their similarity scores
    print(results)

    # Finds the single closest matching sentence using the custom function
    closest_sentence = find_closest(query, sentences)

    # Displays the closest matching sentence
    print(closest_sentence)


# Executes main() only when this file is run directly
if __name__ == "__main__":
    main()
