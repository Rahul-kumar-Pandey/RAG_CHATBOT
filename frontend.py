import streamlit as st
from langchain_core.messages import HumanMessage
import uuid
from llmcommunication import callLLM
from ingestion import create_vector_store

#--------------session state-----------------
if "conversations" not in st.session_state:
    st.session_state.conversations = []

#load previous conversations
for conversation in st.session_state.conversations:
    st.chat_message("user").write(conversation["user"])
    st.chat_message("assistant").write(conversation["assistant"])
#--------------session state end-------------

#--------------side bar UI-----------------
st.sidebar.title("Chat with your PDF")
st.sidebar.markdown("Upload your PDF and start chatting!")
uploaded_file = st.sidebar.file_uploader("Choose a file")
if uploaded_file is not None:
    st.sidebar.success("File uploaded successfully!")
    vector_store = create_vector_store(uploaded_file)


st.sidebar.header("My conversations")
#--------------side bar UI end-----------------

user_input = st.chat_input("Type your message here...")

if user_input:
    st.chat_message("user").write(user_input)
    
    response = callLLM(user_input, vector_store)
    st.chat_message("assistant").write(response)
    st.session_state.conversations.append({
        "user": user_input,
        "assistant": response
    })

