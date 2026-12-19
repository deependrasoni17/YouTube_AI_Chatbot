import os
from pathlib import Path

# Force CPU execution for the embedding model
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import streamlit as st

from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter


# --------------------------------------------------
# Step 1: Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="YouTube AI Assistant",
    page_icon="▶️",
    layout="wide",
)


# --------------------------------------------------
# Step 2: Check Groq API key
# --------------------------------------------------

if not os.getenv("GROQ_API_KEY"):
    try:
        os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]

    except Exception:
        st.error("Groq API key is not configured.")
        st.stop()


# Import after configuring the API key
from cloud_chatbot import create_chain, stream_answer
from build_index import extract_video_id, get_embeddings


# --------------------------------------------------
# Step 3: Available demo videos
# --------------------------------------------------

DEMO_VIDEOS = {
    "Demo Video 1": "8C32XBcvfh8",
    "Demo Video 2": "nnEZVVC4Ap8",
}

# Show a demo only if both index files are present.
DEMO_VIDEOS = {
    name: video_id
    for name, video_id in DEMO_VIDEOS.items()
    if all(
        (
            Path(__file__).parent
            / "faiss_index_v2"
            / video_id
            / filename
        ).is_file()
        for filename in ("index.faiss", "index.pkl")
    )
}


# --------------------------------------------------
# Step 4: Cache RAG chains
# --------------------------------------------------

@st.cache_resource(max_entries=2)
def get_chain(video_id):
    return create_chain(video_id)


# --------------------------------------------------
# Step 5: Initialize session state
# --------------------------------------------------

if "video_id" not in st.session_state:
    st.session_state.video_id = None

if "messages" not in st.session_state:
    st.session_state.messages = []


# --------------------------------------------------
# Step 6: Application header
# --------------------------------------------------

st.title("▶️ YouTube AI Assistant")

st.markdown("**Watch less. Understand more.**")

st.caption(
    "Chat with YouTube videos using "
    "Retrieval-Augmented Generation."
)

st.divider()


# --------------------------------------------------
# Step 7: Sidebar and video processing
# --------------------------------------------------

with st.sidebar:

    st.header("Video Workspace")

    selected_demo = st.selectbox(
        "Select video source",
        ["Custom YouTube URL"] + list(DEMO_VIDEOS),
    )

    url = st.text_input(
        "YouTube URL or video ID",
        placeholder="https://www.youtube.com/watch?v=...",
    )

    with st.expander("Manual transcript fallback"):

        transcript = st.text_area(
            "Paste a transcript you have permission to use",
            max_chars=180000,
            height=150,
        )

        st.caption(
            "Use this if automatic transcript fetching fails. "
            "Manual transcripts do not include timestamp citations."
        )

    if st.button(
        "Process Video",
        type="primary",
        use_container_width=True,
    ):

        try:
            # Use the entered URL if present; otherwise use the
            # selected demo video's ID.
            video_input = (
                url.strip()
                or DEMO_VIDEOS.get(selected_demo, "")
            )

            video_id = (
                extract_video_id(video_input)
                if video_input
                else None
            )

            if not video_id and not transcript.strip():
                raise ValueError(
                    "Provide a YouTube URL or a manual transcript."
                )

            with st.spinner("Processing video knowledge base..."):

                if transcript.strip():
                    # Manual transcript path
                    splitter = RecursiveCharacterTextSplitter(
                        chunk_size=1000,
                        chunk_overlap=200,
                    )

                    docs = splitter.create_documents(
                        [transcript.strip()]
                    )

                    store = FAISS.from_documents(
                        docs,
                        get_embeddings(),
                    )

                    chain = create_chain(
                        video_id,
                        vector_store=store,
                    )

                else:
                    # Automatic transcript / existing index path
                    chain = get_chain(video_id)

            st.session_state.active_chain = chain
            st.session_state.video_id = video_id
            st.session_state.messages = []

            st.success("Video processed successfully!")

        except Exception as e:

            # Log only the exception type and status code.
            # Do not print API keys, transcript content, or full
            # exception messages.
            print(
                "VIDEO_PROCESSING_ERROR:",
                type(e).__name__,
                "status_code:",
                getattr(e, "status_code", None),
                flush=True,
            )

            st.session_state.video_id = None
            st.session_state.messages = []

            # Remove a previously loaded chain after failure.
            st.session_state.pop("active_chain", None)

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

    st.markdown(
        """
- **LLM:** GPT-OSS-20B
- **Inference:** Groq Cloud
- **Embeddings:** Multilingual E5
- **Vector Database:** FAISS
- **Framework:** LangChain
- **Interface:** Streamlit
- **Architecture:** RAG
        """
    )

    st.divider()

    st.caption("Developed by Deependra Soni")

    st.markdown(
        "[GitHub Repository]"
        "(https://github.com/deependrasoni17/YouTube_AI_Chatbot)"
    )


# --------------------------------------------------
# Step 8: Main chat interface
# --------------------------------------------------

st.subheader("Chat with your video")

active_video = st.session_state.get("active_chain") is not None

if not active_video:
    st.info(
        "Enter a YouTube URL, paste a transcript, "
        "or provide both. Then click Process Video."
    )


# --------------------------------------------------
# Step 9: Quick actions
# --------------------------------------------------

col1, col2, col3, col4 = st.columns(4)

with col1:
    summarize = st.button(
        "📝 Summarize",
        use_container_width=True,
        disabled=not active_video,
    )

with col2:
    takeaways = st.button(
        "💡 Key Takeaways",
        use_container_width=True,
        disabled=not active_video,
    )

with col3:
    topics = st.button(
        "📚 Main Topics",
        use_container_width=True,
        disabled=not active_video,
    )

with col4:
    clear = st.button(
        "🗑️ Clear Chat",
        use_container_width=True,
    )


# --------------------------------------------------
# Step 10: Clear chat history
# --------------------------------------------------

if clear:
    st.session_state.messages = []


# --------------------------------------------------
# Step 11: Display conversation history
# --------------------------------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# --------------------------------------------------
# Step 12: Chat input
# --------------------------------------------------

question = st.chat_input(
    "Ask anything about this video...",
    disabled=not active_video,
    max_chars=1500,
)


# --------------------------------------------------
# Step 13: Handle quick actions
# --------------------------------------------------

if summarize:
    question = "Summarize this video."

elif takeaways:
    question = "Summarize the key points of this video."

elif topics:
    question = (
        "Summarize this video by listing "
        "the main topics discussed."
    )


# --------------------------------------------------
# Step 14: Generate chatbot response
# --------------------------------------------------

if question and active_video:

    history = st.session_state.messages.copy()

    st.session_state.messages.append(
        {
            "role": "user",
            "content": question,
        }
    )

    # Display user message
    with st.chat_message("user"):
        st.markdown(question)

    # Display assistant response
    with st.chat_message("assistant"):

        try:
            chain = st.session_state.active_chain

            response = st.write_stream(
                stream_answer(
                    question,
                    chain,
                    history,
                )
            )

        except Exception as e:

            # Safe diagnostic information for server logs.
            print(
                "ANSWER_GENERATION_ERROR:",
                type(e).__name__,
                "status_code:",
                getattr(e, "status_code", None),
                flush=True,
            )

            response = (
                "Unable to generate a response. "
                "Please try again. If the problem continues, "
                "check the application logs."
            )

            st.error(response)

    # Save the assistant response in chat history.
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": response,
        }
    )


# --------------------------------------------------
# Step 15: Footer
# --------------------------------------------------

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