
import os

# Force CPU execution
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import streamlit as st


# Step 1: Page configuration
st.set_page_config(
    page_title="YouTube AI Assistant",
    page_icon="▶️",
    layout="wide"
)


# Step 2: Check API key
if not os.getenv("GROQ_API_KEY"):
    try:
        os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]
    except Exception:
        st.error("Groq API key is not configured.")
        st.stop()


from cloud_chatbot import create_chain, stream_answer
from build_index import extract_video_id, get_embeddings
from pathlib import Path
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter


# Step 3: Available demo videos
DEMO_VIDEOS = {
    "Demo Video 1": "8C32XBcvfh8",
    "Demo Video 2": "nnEZVVC4Ap8"
}

DEMO_VIDEOS = {
    name: video_id
    for name, video_id in DEMO_VIDEOS.items()
    if all(
        (Path(__file__).parent / "faiss_index_v2" /
         video_id / filename).is_file()
        for filename in ("index.faiss", "index.pkl")
    )
}




# Step 4: Cache RAG chains
@st.cache_resource(max_entries=2)
def get_chain(video_id):
    return create_chain(video_id)


# Step 5: Initialize session state
if "video_id" not in st.session_state:
    st.session_state.video_id = None

if "messages" not in st.session_state:
    st.session_state.messages = []


# Step 6: Application header
st.title("▶️ YouTube AI Assistant")

st.markdown(
    "**Watch less. Understand more.**"
)

st.caption(
    "Chat with YouTube videos using "
    "Retrieval-Augmented Generation."
)

st.divider()


# Step 7: Sidebar
with st.sidebar:

    st.header("Video Workspace")

    selected_demo = st.selectbox(
        "Select video source",
        ["Custom YouTube URL"] + list(DEMO_VIDEOS)
    )

    url = st.text_input(
        "YouTube URL or video ID",
        placeholder="https://www.youtube.com/watch?v=..."
    )

    with st.expander("Manual transcript fallback"):
        transcript = st.text_area(
            "Paste a transcript you have permission to use",
            max_chars=180000,
            height=150
        )
        st.caption(
            "Use this if automatic transcript fetching fails. "
            "Manual transcripts do not include timestamp citations."
        )

    if st.button(
        "Process Video",
        type="primary",
        use_container_width=True
    ):
        try:
            video_id = extract_video_id(
                url.strip() or DEMO_VIDEOS.get(selected_demo, "")
            )

            with st.spinner("Processing video knowledge base..."):

                if transcript.strip():
                    splitter = RecursiveCharacterTextSplitter(
                        chunk_size=1000,
                        chunk_overlap=200
                    )

                    docs = splitter.create_documents(
                        [transcript.strip()]
                    )

                    store = FAISS.from_documents(
                        docs, get_embeddings()
                    )

                    chain = create_chain(
                        video_id, vector_store=store
                    )

                else:
                    chain = get_chain(video_id)

            st.session_state.active_chain = chain
            st.session_state.video_id = video_id
            st.session_state.messages = []

            st.success("Video processed successfully!")

        except Exception as e:
            print("Video processing error:", type(e).__name__)

            st.session_state.video_id = None
            st.session_state.messages = []

            st.error(
                "Unable to process this video. Check the URL "
                "or paste its transcript using the fallback option."
            )

    # Video preview
    if st.session_state.video_id:

        video_url = (
            "https://www.youtube.com/watch?v="
            + st.session_state.video_id
        )

        st.video(video_url)

        st.markdown(
            f"[Watch original video]({video_url})"
        )


    st.divider()

    # Technology stack
    st.header("Technology Stack")

    st.markdown("""
- **LLM:** GPT-OSS-20B
- **Inference:** Groq Cloud
- **Embeddings:** Multilingual E5
- **Vector Database:** FAISS
- **Framework:** LangChain
- **Interface:** Streamlit
- **Architecture:** RAG
    """)

    st.divider()

    st.caption(
        "Developed by Deependra Soni"
    )

    st.markdown(
        "[GitHub Repository]"
        "(https://github.com/deependrasoni17/YouTube_AI_Chatbot)"
    )


# Step 8: Main chat interface
st.subheader("Chat with your video")

active_video = (
    st.session_state.video_id is not None
)

if not active_video:

    st.info(
        "Select and process a demo video "
        "from the sidebar to begin."
    )


# Step 9: Quick actions
col1, col2, col3, col4 = st.columns(4)

with col1:

    summarize = st.button(
        "📝 Summarize",
        use_container_width=True,
        disabled=not active_video
    )

with col2:

    takeaways = st.button(
        "💡 Key Takeaways",
        use_container_width=True,
        disabled=not active_video
    )

with col3:

    topics = st.button(
        "📚 Main Topics",
        use_container_width=True,
        disabled=not active_video
    )

with col4:

    clear = st.button(
        "🗑️ Clear Chat",
        use_container_width=True
    )


# Step 10: Clear chat history
if clear:

    st.session_state.messages = []


# Step 11: Display conversation history
for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


# Step 12: Chat input
question = st.chat_input(
    "Ask anything about this video...",
    disabled=not active_video,
    max_chars=1500
)


# Step 13: Handle quick actions
if summarize:

    question = "Summarize this video."

elif takeaways:

    question = (
        "Summarize the key points of this video."
    )

elif topics:

    question = (
        "Summarize this video by listing "
        "the main topics discussed."
    )


# Step 14: Generate chatbot response
if question and active_video:

    history = st.session_state.messages.copy()

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    # Display user message
    with st.chat_message("user"):

        st.markdown(question)


    # Display streaming assistant response
    with st.chat_message("assistant"):

        try:

            chain = st.session_state.active_chain

            response = st.write_stream(
                stream_answer(
                    question,
                    chain,
                    history
                )
            )

        except Exception:

            response = (
                "Unable to generate a response. "
                "The API may be temporarily unavailable "
                "or its usage limit may have been reached. "
                "Please try again."
            )

            st.error(response)


    # Save assistant response
    st.session_state.messages.append({
        "role": "assistant",
        "content": response
    })


# Step 15: Footer
st.divider()

st.caption(
    "YouTube AI Assistant | "
    "Cloud-based LLM Inference | "
    "Retrieval-Augmented Generation"
)

st.caption(
    "AI-generated answers may contain errors. "
    "Verify important information using the video."
)
