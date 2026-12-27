import os
import time
import dotenv
import tiktoken
import streamlit as st
from openai import OpenAI

dotenv.load_dotenv()


class ChatBot:
    def __init__(self):
        self.llm = OpenAI(
            api_key = os.getenv("GROQ_API_KEY") or st.secrets.get("GROQ_API_KEY"),
            #api_key=os.getenv("GROQ_API_KEY"),
            base_url="https://api.groq.com/openai/v1",
        )
        self.messages = [
            {
                "role": "system",
                "content": (
                    "Instructions: You are a helpful assistant, your name is Zahid_bot. "
                    "Introduce yourself in your first message. Give short and helpful answers."
                ),
            }
        ]
        self.total_tokens = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.iteration = 0

    def summarize_messages(self):
        if self.iteration % 5 != 0:
            return
        system_messages = [m for m in self.messages if m["role"] == "system"]
        other_messages = [m for m in self.messages if m["role"] != "system"]
        early_messages, last_messages = (other_messages[0:5], other_messages[5:])

        if not early_messages:
            return

        response = self.llm.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=[
                {
                    "role": "system",
                    "content": "Summarize these messages concisely keeping key facts and decisions.",
                },
                *early_messages,
            ],
        )

        summary_msg = {
            "role": "system",
            "content": f"This is summary of 5 early messages:\n{response.choices[0].message.content}",
        }
        self.messages = [*system_messages, summary_msg, *last_messages]
        st.toast("Conversation summarized!")

    def stream_bot(self, user_message):
        self.messages.append({"role": "user", "content": user_message})

        response = self.llm.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=self.messages,
            stream=True,
        )

        response_text = ""
        for chunk in response:
            if chunk.choices:
                delta = chunk.choices[0].delta.content
                if delta:
                    clean_delta = delta.replace("**", "")
                    response_text += clean_delta
                    time.sleep(0.05)
                    yield clean_delta
            if getattr(chunk, "usage", None):
                self.total_tokens += chunk.usage.total_tokens
                self.input_tokens += chunk.usage.prompt_tokens
                self.output_tokens += chunk.usage.completion_tokens

        self.messages.append({"role": "assistant", "content": response_text})
        self.iteration += 1
        self.summarize_messages()


# --- Streamlit UI ---
st.set_page_config(page_title="Zahid_bot", page_icon="🤖")
st.title("🤖 Zahid_bot")

# Persist ChatBot instance across Streamlit reruns
if "bot" not in st.session_state:
    st.session_state.bot = ChatBot()

bot = st.session_state.bot
encoding = tiktoken.get_encoding("cl100k_base")

# Sidebar: Token usage, cost report, and reset button
with st.sidebar:
    st.header("📊 Session Report")
    cost = (bot.input_tokens * 0.05 + bot.output_tokens * 0.08) / 1_000_000
    st.metric("Total Tokens", f"{bot.total_tokens} / 3000")
    st.write(f"**Input Tokens:** {bot.input_tokens}")
    st.write(f"**Output Tokens:** {bot.output_tokens}")
    st.write(f"**Estimated Cost:** `${cost:.6f}`")
    st.write(f"**Iterations:** {bot.iteration}")

    if st.button("Reset Chat"):
        st.session_state.bot = ChatBot()
        st.rerun()

# Render existing chat history (skipping system prompts)
for msg in bot.messages:
    if msg["role"] != "system":
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

# Chat input box
if prompt := st.chat_input("Ask something..."):
    token_count = len(encoding.encode(prompt))

    if token_count > 10:
        st.warning(f"Limit phrases used ({token_count}/10 tokens). Please enter a shorter prompt.")
    elif bot.total_tokens > 3000:
        st.error("Total session token limit (3000) exceeded. Click 'Reset Chat' in the sidebar.")
    else:
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            st.write_stream(bot.stream_bot(prompt))

        st.rerun()  # Refresh sidebar token metrics immediately
