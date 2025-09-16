import streamlit as st
from dotenv import load_dotenv # load .env into os.environ
import os 
from langchain_groq import ChatGroq # groq llm integration 
from langchain.memory import ConversationBufferMemory # memory backend for chat
from langchain.chains import ConversationChain # it wires LLM + memory
import time

# ==============================
# CONFIG & ENVIRONMENT
# ==============================
st.set_page_config(
    page_title="Conversational Chatbot",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="expanded"
)

load_dotenv()
os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")

# ==============================
# CUSTOM CSS
# ==============================
st.markdown("""
    <style>
    body {
        background: linear-gradient(to right, #1f1c2c, #928DAB);
    }
    .chat-message {
        padding: 12px 18px;
        border-radius: 20px;
        margin: 10px 0;
        max-width: 75%;
        animation: fadeIn 0.4s ease-in-out;
        font-size: 16px;
    }
    .user-message {
        background: linear-gradient(135deg, #6EE7B7 0%, #3B82F6 100%);
        color: white;
        margin-left: auto;
    }
    .bot-message {
        background: linear-gradient(135deg, #FDE68A 0%, #F59E0B 100%);
        color: black;
        margin-right: auto;
    }
    .avatar {
        width: 35px;
        height: 35px;
        border-radius: 50%;
        display: inline-block;
        margin: 5px;
    }
    .chat-container {
        display: flex;
        align-items: center;
    }
    @keyframes fadeIn {
        from {opacity: 0; transform: translateY(10px);}
        to {opacity: 1; transform: translateY(0);}
    }
    </style>
""", unsafe_allow_html=True)

# ==============================
# SIDEBAR SETTINGS
# ==============================
st.sidebar.title("⚙️ Settings")

model_name = st.sidebar.selectbox(
    "Select Groq Model",
    ["gemma2-9b-it", "deepseek-r1-distill-llama-70b", "openai/gpt-oss-120b"]
)

temperature = st.sidebar.slider("Temperature", 0.0, 1.0, 0.7, 0.05)
max_tokens = st.sidebar.slider("Max Tokens", 50, 500, 150, 10)

# ==============================
# SESSION STATE MANAGEMENT
# ==============================
if "chats" not in st.session_state:
    st.session_state.chats = {}  # store multiple chat sessions
if "current_chat" not in st.session_state:
    st.session_state.current_chat = "Default Chat"
if "memory" not in st.session_state:
    st.session_state.memory = ConversationBufferMemory(return_messages=True)

# ==============================
# CHAT HISTORY PANEL (LEFT)
# ==============================
st.sidebar.subheader("💬 Chat Sessions")
chat_name = st.sidebar.text_input("➕ New Chat Name")

if st.sidebar.button("Create Chat") and chat_name.strip():
    st.session_state.chats[chat_name] = []
    st.session_state.current_chat = chat_name

if st.session_state.chats:
    chosen = st.sidebar.radio("Select Chat", list(st.session_state.chats.keys()))
    st.session_state.current_chat = chosen

# Initialize current chat messages
if st.session_state.current_chat not in st.session_state.chats:
    st.session_state.chats[st.session_state.current_chat] = []

messages = st.session_state.chats[st.session_state.current_chat]

# ==============================
# HEADER + CLEAR CHAT BUTTON
# ==============================
col1, col2 = st.columns([8, 2])

with col1:
    st.markdown(
        f"""
        <div style="padding:10px;">
            <h1 style="color:white; font-size:38px;">💬 Conversational Chatbot</h1>
            <p style="font-size:18px; color:#f1f1f1;">
                Current Chat: <b>{st.session_state.current_chat}</b>
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )



# ==============================
# DISPLAY MESSAGES
# ==============================
for msg in messages:
    if msg["role"] == "user":
        st.markdown(
            f"""
            <div class="chat-container" style="justify-content:flex-end;">
                <div class="chat-message user-message">{msg["content"]}</div>
                <img src="https://cdn-icons-png.flaticon.com/512/847/847969.png" class="avatar">
            </div>
            """,
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            f"""
            <div class="chat-container" style="justify-content:flex-start;">
                <img src="https://cdn-icons-png.flaticon.com/512/4712/4712109.png" class="avatar">
                <div class="chat-message bot-message">{msg["content"]}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

# ==============================
# USER INPUT
# ==============================
user_input = st.chat_input("Type your message...")

if user_input:
    messages.append({"role": "user", "content": user_input})

    # Initialize Groq LLM
    llm = ChatGroq(
        model_name=model_name,
        temperature=temperature,
        max_tokens=max_tokens
    )

    conv = ConversationChain(
        llm=llm,
        memory=st.session_state.memory,
        verbose=False
    )

    # Simulated typing delay
    with st.spinner("🤖 Bot is typing..."):
        time.sleep(1.5)
        bot_reply = conv.predict(input=user_input)
        messages.append({"role": "bot", "content": bot_reply})

    # Save back into session
    st.session_state.chats[st.session_state.current_chat] = messages
    st.rerun()



