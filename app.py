import gradio as gr
import traceback
from urllib.request import build_opener, ProxyHandler
from functools import lru_cache
from chatbot import create_chain, stream_answer
from build_index import extract_video_id


# Cache recently created RAG chains
@lru_cache(maxsize=4)
def get_chain(video_id):
    return create_chain(video_id)

# Check whether the local LLM server is reachable
def check_llm_server():

    try:
        opener = build_opener(ProxyHandler({}))

        with opener.open(
            "http://127.0.0.1:8001/v1/models",
            timeout=3
        ) as response:

            return response.status == 200

    except Exception:
        return False

# Process YouTube video
def process_video(url):

    try:
        video_id = extract_video_id(url)

        get_chain(video_id)

        return (
            video_id,
            f"Video processed successfully: {video_id}",
            []
        )

    except Exception as e:
        return None, f"Error: {e}", []


# Generate streaming chatbot response
def respond(message, history, video_id):

    history = list(history or [])

    if not message.strip():
        yield "", history
        return

    updated_history = history + [
        {"role": "user", "content": message}
    ]

    # Check whether a video is selected
    if not video_id:

        yield "", updated_history + [
            {
                "role": "assistant",
                "content": "Please process a YouTube video first."
            }
        ]

        return

    # Show processing message
    yield "", updated_history + [
        {"role": "assistant", "content": "Processing..."}
    ]

    answer = ""

    try:

        chain = get_chain(video_id)

        # Stream the answer
        for chunk in stream_answer(message, chain, history):

            answer += chunk

            yield "", updated_history + [
                {
                    "role": "assistant",
                    "content": answer
                }
            ]

    except Exception:

        # Print detailed error in terminal
        traceback.print_exc()

        # Identify connection problem
        if not check_llm_server():

            error_message = (
                "**LLM Server Unavailable**\n\n"
                "Please restart the local Qwen server "
                "on port 8001 and try again."
            )

        else:

            error_message = (
                "**Something went wrong.**\n\n"
                "Please try again. If the problem continues, "
                "check the server terminal for details."
            )

        # Preserve partially generated answer
        if answer:
            error_message = answer + "\n\n" + error_message

        yield "", updated_history + [
            {
                "role": "assistant",
                "content": error_message
            }
        ]

# Process video and generate video preview
def process_video_with_preview(url):

    video_id, status, history = process_video(url)

    if not video_id:

        return video_id, status, history, ""

    preview = f"""
    <iframe
        src="https://www.youtube-nocookie.com/embed/{video_id}"
        style="width:100%; aspect-ratio:16/9;
               border:0; border-radius:12px;"
        title="YouTube video preview"
        loading="lazy"
        allowfullscreen>
    </iframe>

    <p>
        <a href="https://www.youtube.com/watch?v={video_id}"
           target="_blank" rel="noopener noreferrer">
            Open original video on YouTube
        </a>
    </p>
    """

    return video_id, status, history, preview

# Custom UI styling
CSS = """
.gradio-container {
    max-width: 1450px !important;
    margin: auto !important;
}

#app-header {
    background: linear-gradient(120deg, #171717, #333333);
    padding: 24px;
    border-radius: 16px;
    margin-bottom: 16px;
}

#app-header h1 {
    color: white !important;
    font-size: 30px;
    margin: 0;
}

#app-header p {
    color: #dddddd !important;
    margin-top: 8px;
}

#sidebar {
    border: 1px solid var(--border-color-primary);
    border-radius: 16px;
    padding: 16px;
}

#chat-panel {
    border: 1px solid var(--border-color-primary);
    border-radius: 16px;
    padding: 16px;
}

#process-btn {
    min-height: 44px;
    border-radius: 10px;
}

#send-btn {
    min-height: 44px;
    border-radius: 10px;
}

#video-preview {
    border-radius: 12px;
    overflow: hidden;
}

#footer {
    text-align: center;
    opacity: 0.7;
    font-size: 13px;
    margin-top: 12px;
}
"""


# Configure theme
theme = gr.themes.Soft(
    primary_hue="red",
    secondary_hue="gray",
    neutral_hue="slate"
)

GRADIO_MAJOR = int(gr.__version__.split(".")[0])

block_kwargs = {
    "title": "YouTube AI Assistant"
}

launch_kwargs = {
    "server_name": "127.0.0.1",
    "server_port": 7861,
    "share": False
}

# Support Gradio 5 and Gradio 6
if GRADIO_MAJOR >= 6:

    launch_kwargs.update({
        "theme": theme,
        "css": CSS
    })

else:

    block_kwargs.update({
        "theme": theme,
        "css": CSS
    })


# Main Gradio application
with gr.Blocks(**block_kwargs) as demo:

    video_state = gr.State(None)

    # Header
    gr.HTML("""
        <h1>▶ YouTube AI Assistant</h1>
        <p>Watch less. Understand more.
        Ask questions, explore topics and summarize videos.</p>
    """, elem_id="app-header")

    with gr.Row():

        # LEFT COLUMN: Video workspace
        with gr.Column(scale=1, min_width=300,
                       elem_id="sidebar"):

            gr.Markdown("## Video Workspace")

            url_input = gr.Textbox(
                label="YouTube URL",
                placeholder="https://www.youtube.com/watch?v=...",
                lines=1
            )

            process_btn = gr.Button(
                "Process Video",
                variant="primary",
                elem_id="process-btn"
            )

            status = gr.Textbox(
                label="Processing Status",
                value="Waiting for a YouTube video...",
                interactive=False,
                lines=2
            )

            video_preview = gr.HTML(
                value="",
                elem_id="video-preview"
            )

            gr.Markdown("---")

            # Quick action buttons
            gr.Markdown("### Quick Actions")

            summary_btn = gr.Button(
                "📝 Summarize Video"
            )

            takeaways_btn = gr.Button(
                "💡 Key Takeaways"
            )

            topics_btn = gr.Button(
                "📚 Topics Discussed"
            )

            gr.Markdown("---")

            gr.Markdown("""
### Powered By

- **LLM:** Qwen 2.5 Coder 7B
- **Embeddings:** Multilingual E5
- **Vector Database:** FAISS
- **Framework:** LangChain
- **Inference:** Local GPU + vLLM
            """)


        # RIGHT COLUMN: Chat interface
        with gr.Column(scale=2, min_width=360,
                       elem_id="chat-panel"):

            with gr.Row():

                gr.Markdown("## Chat with your video")

                clear_btn = gr.Button(
                    "Clear Chat",
                    size="sm",
                    scale=0
                )

            gr.Markdown(
                "Ask questions in English or Hindi "
                "and explore relevant video sections."
            )

            # Gradio version compatibility
            if GRADIO_MAJOR >= 6:

                chatbox = gr.Chatbot(
                    label="Conversation",
                    height=550
                )

            else:

                chatbox = gr.Chatbot(
                    label="Conversation",
                    height=550,
                    type="messages"
                )

            with gr.Row():

                question = gr.Textbox(
                    placeholder="Ask anything about this video...",
                    show_label=False,
                    scale=5,
                    lines=1
                )

                send_btn = gr.Button(
                    "Send ➤",
                    variant="primary",
                    scale=1,
                    elem_id="send-btn"
                )

            gr.Markdown(
                "*Answers are generated from the video transcript "
                "and may contain errors.*"
            )

    # Footer
    gr.Markdown(
        "YouTube AI Assistant | "
        "Local LLM Inference | "
        "Retrieval-Augmented Generation",
        elem_id="footer"
    )


    # Process video
    process_btn.click(
        fn=process_video_with_preview,
        inputs=[url_input],
        outputs=[
            video_state,
            status,
            chatbox,
            video_preview
        ],
        concurrency_id="rag",
        concurrency_limit=1
    )


    # Send question using button
    send_btn.click(
        fn=respond,
        inputs=[question, chatbox, video_state],
        outputs=[question, chatbox],
        concurrency_id="rag",
        concurrency_limit=1
    )


    # Send question using Enter
    question.submit(
        fn=respond,
        inputs=[question, chatbox, video_state],
        outputs=[question, chatbox],
        concurrency_id="rag",
        concurrency_limit=1
    )


    # Clear conversation
    clear_btn.click(
        fn=lambda: ("", []),
        outputs=[question, chatbox],
        concurrency_id="rag",
        concurrency_limit=1
    )


    # Quick action: Full-video summary
    summary_btn.click(
        fn=lambda: "Summarize this video.",
        inputs=None,
        outputs=[question],
        concurrency_id="rag",
        concurrency_limit=1
    )


    # Quick action: Key takeaways
    takeaways_btn.click(
        fn=lambda: "Summarize the key points of this video.",
        inputs=None,
        outputs=[question],
        concurrency_id="rag",
        concurrency_limit=1
    )


    # Quick action: Topics discussed
    topics_btn.click(
        fn=lambda: "Summarize this video by listing the main topics discussed.",
        inputs=None,
        outputs=[question],
        concurrency_id="rag",
        concurrency_limit=1
    )


# Launch application
if __name__ == "__main__":

    demo.queue().launch(**launch_kwargs)