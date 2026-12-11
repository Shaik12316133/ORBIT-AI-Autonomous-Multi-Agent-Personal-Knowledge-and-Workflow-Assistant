import streamlit as st
from chat_bot import ChatBot

# Configure the Streamlit page
st.set_page_config(
    page_title="ChowBot",
    page_icon="🤖"
)

# Display the application title
st.title("🤖 My AI ChowBot")

# Create a chatbot instance and store it in session state
if "bot" not in st.session_state:
    st.session_state.bot = ChatBot()

# Store conversation history in session state
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Display previous messages
for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.write(message["content"])

# Accept user input
user_input = st.chat_input("Ask something...")

if user_input:

    # Display the user's message
    with st.chat_message("user"):
        st.write(user_input)

    # Generate the response using your existing chatbot
    with st.chat_message("assistant"):
        response = st.session_state.bot.bot(user_input)
        st.write(response)

    # Save both messages in the chat history
    st.session_state.chat_history.append({
        "role": "user",
        "content": user_input
    })

    st.session_state.chat_history.append({
        "role": "assistant",
        "content": response
    })
