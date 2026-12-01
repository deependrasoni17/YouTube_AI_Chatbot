# YouTube AI Chatbot

An intelligent YouTube video question-answering system powered by
Retrieval-Augmented Generation (RAG), local Large Language Models
(LLMs), and multilingual semantic search.

The application allows users to interact with YouTube videos, ask
context-specific questions, generate structured summaries, and
navigate relevant video sections through clickable timestamps.

The entire LLM inference pipeline runs locally using Qwen and vLLM,
without requiring paid LLM APIs.

---

## Key Features

- **Dynamic Video Processing:** Accepts YouTube URLs and video IDs.
- **Automatic Transcript Extraction:** Retrieves available video captions.
- **Retrieval-Augmented Generation:** Generates answers using relevant
  transcript sections.
- **Multilingual Support:** Supports English and Hindi interactions.
- **Semantic Search:** Uses multilingual embeddings and FAISS.
- **Conversational Memory:** Understands context-dependent follow-up
  questions.
- **Timestamp Citations:** Provides clickable links to relevant video
  sections.
- **Real-Time Streaming:** Displays answers progressively during
  generation.
- **Full-Video Summarization:** Generates structured summaries using a
  token-aware hierarchical Map-Reduce approach.
- **Persistent Vector Storage:** Reuses previously generated video
  indexes.
- **Local LLM Inference:** Eliminates dependency on paid LLM APIs.
- **Interactive User Interface:** Provides a Gradio-based chat interface
  with an embedded YouTube video preview.
- **Error Handling:** Handles invalid inputs and backend service errors.
- **Performance Evaluation:** Measures execution success, response
  latency, and streaming behavior.

---

## System Architecture

```mermaid
flowchart TD
    A[YouTube URL] --> B[Transcript Extraction]
    B --> C[Timestamp-Aware Text Chunking]
    C --> D[Multilingual E5 Embeddings]
    D --> E[FAISS Vector Database]

    F[User Question] --> G[Conversation History]
    G --> H[Standalone Question Generation]
    H --> I[Semantic Retrieval]
    E --> I

    I --> J[Context and Prompt Construction]
    J --> K[Qwen LLM via vLLM]
    K --> L[Streaming Answer]
    L --> M[Timestamp Citations]
    M --> N[Gradio Interface]

    E --> O[Token-Aware Batching]
    O --> P[Section-Level Summarization]
    P --> Q[Hierarchical Summary Reduction]
    Q --> R[Final Structured Summary]
    R --> N
```

---

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Large Language Model | Qwen2.5-Coder-7B-Instruct |
| LLM Inference Engine | vLLM |
| Embedding Model | intfloat/multilingual-e5-small |
| Vector Database | FAISS |
| RAG Framework | LangChain |
| Transcript Extraction | YouTube Transcript API |
| User Interface | Gradio |
| Model Ecosystem | Hugging Face |
| Deep Learning Framework | PyTorch |
| Tokenization | Hugging Face Transformers |
| Development Environment | VS Code Remote SSH |
| Operating System | Linux |

---

## Project Structure

```text
YouTube_AI_Chatbot/
│
├── app.py
├── build_index.py
├── chatbot.py
├── summarizer.py
├── evaluate.py
├── requirements.txt
├── README.md
└── .gitignore
```

### File Descriptions

| File | Description |
|---|---|
| `app.py` | Gradio interface, video processing, streaming chat, and error handling |
| `build_index.py` | Transcript extraction, timestamp-aware chunking, embeddings, and FAISS index creation |
| `chatbot.py` | RAG pipeline, question rewriting, conversational memory, and timestamp citations |
| `summarizer.py` | Token-aware hierarchical video summarization |
| `evaluate.py` | Automated performance and functional evaluation |
| `requirements.txt` | Required Python dependencies |
| `.gitignore` | Excludes generated files, environments, caches, and sensitive information |

---

## How It Works

### 1. Transcript Extraction

The application extracts the video ID from the provided YouTube URL
and retrieves available captions using the YouTube Transcript API.

### 2. Timestamp-Aware Chunking

The transcript is divided into overlapping text chunks while
preserving the corresponding video timestamps.

| Parameter | Value |
|---|---|
| Chunk Size | 1000 characters |
| Chunk Overlap | 200 characters |

### 3. Embedding Generation

Transcript chunks are converted into dense vector representations
using the multilingual E5-small embedding model.

- Embedding dimension: 384
- Normalized embeddings
- Multilingual semantic representation
- CPU-based embedding inference

### 4. Vector Indexing

The embeddings are stored in a FAISS vector database for efficient
similarity search.

Previously processed videos are cached locally to avoid unnecessary
transcript extraction and embedding generation.

### 5. Retrieval-Augmented Generation

When a user submits a question:

1. Conversation history is considered when rewriting follow-up questions.
2. The question is converted into a standalone query when required.
3. The retriever identifies relevant transcript chunks.
4. Retrieved context is combined with a structured prompt.
5. The local Qwen model generates a context-based response.
6. Relevant video timestamps are appended to supported answers.

The retriever uses the top eight transcript chunks for question answering.

### 6. Full-Video Summarization

Long videos are summarized using a hierarchical Map-Reduce strategy:

1. Transcript chunks are grouped into token-aware batches.
2. Each batch is summarized independently.
3. Intermediate summaries are reduced when necessary.
4. A final structured summary is generated.

| Parameter | Value |
|---|---|
| Maximum Batch Size | 4500 tokens |
| Section Summary Limit | 512 tokens |
| Reduction Output Limit | 512 tokens |
| Final Summary Limit | 1536 tokens |
| Summary Temperature | 0.1 |

The summarization pipeline also checks the model's finish reason and
retries truncated outputs with more concise instructions.

---

## Installation and Setup

### Prerequisites

- Python 3.11 recommended
- Linux environment recommended
- Git
- Internet connection for transcript retrieval and initial model downloads
- NVIDIA GPU with sufficient VRAM for local model inference
- CUDA-compatible GPU drivers

### Step 1: Clone the Repository

```bash
git clone https://github.com/deependrasoni17/YouTube_AI_Chatbot.git
cd YouTube_AI_Chatbot
```

### Step 2: Create a Virtual Environment

```bash
python3 -m venv .venv
```

Activate the environment on Linux:

```bash
. .venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### Step 4: Set Up the Local LLM Server

Install vLLM in a separate compatible Python environment.

```bash
python3 -m venv .venv-llm
. .venv-llm/bin/activate
pip install vllm
```

Start the Qwen inference server:

```bash
vllm serve Qwen/Qwen2.5-Coder-7B-Instruct \
    --host 127.0.0.1 \
    --port 8001 \
    --dtype auto \
    --gpu-memory-utilization 0.65 \
    --max-model-len 8192 \
    --max-num-seqs 1
```

GPU memory utilization and context length may need to be adjusted
depending on the available hardware.

The model must also be available in the application environment's
Hugging Face cache for token-aware summarization.

Keep the inference server running while using the application.

### Step 5: Verify the LLM Server

Open another terminal:

```bash
curl --noproxy '*' http://127.0.0.1:8001/v1/models
```

A successful response indicates that the model server is reachable.

### Step 6: Launch the Application

Open another terminal in the project directory:

```bash
. .venv/bin/activate
python app.py
```

Open the application in your browser:

```text
http://127.0.0.1:7861
```

For remote server execution, forward port 7861 using VS Code Remote SSH.

---

## Usage

1. Launch the local LLM inference server.
2. Start the Gradio application.
3. Enter a valid YouTube video URL.
4. Click the video processing button.
5. Ask questions related to the video.
6. Explore relevant video sections using timestamp citations.
7. Generate a structured summary using the available quick actions.

### Example Questions

- What is the main topic of this video?
- Explain the main concept in detail.
- Can you give me an example from the video?
- What are the key points discussed?
- Summarize this video.
- Explain it in simple terms.

The chatbot is instructed to avoid answering questions that are not
supported by the retrieved transcript.

---

## Performance Evaluation

The application was evaluated using eight functional test cases on
a long-form YouTube podcast.

### Evaluation Categories

| Test | Category | Execution Status |
|---|---|---|
| 1 | Factual Question | Successful |
| 2 | Conversation Memory | Successful |
| 3 | Conceptual Question | Successful |
| 4 | Information Retrieval | Successful |
| 5 | Reasoning | Successful |
| 6 | Out-of-Context Question | Successful |
| 7 | Full-Video Summarization | Successful |
| 8 | Greeting | Successful |

### Final Evaluation Results

| Metric | Result |
|---|---:|
| Total Test Cases | 8 |
| Successfully Executed Tests | 8 |
| Execution Success Rate | 100% |
| Average Response Time | 10.123 seconds |
| Average First Output Latency for Standard RAG Questions | 0.150 seconds |
| Cached Video Loading Time | 0.046 seconds |
| Full-Video Summary Generation Time | 65.239 seconds |
| Transcript Chunks | 177 |
| Embedding Dimension | 384 |
| Summary Batches | 9 |
| Final Summary Length | 822 tokens |

### Performance Comparison

| Version | Average Response Time | Execution Success Rate |
|---|---:|---:|
| Initial Implementation | 11.354 seconds | 100% |
| Improved Prompt Engineering | 8.431 seconds | 100% |
| Optimized Summarization | 10.123 seconds | 100% |

The final implementation achieved approximately a 10.84% reduction
in average response time compared with the initial implementation,
while also increasing the final summary output budget.

All nine intermediate summarization batches and the final summary
completed without reaching their output token limits in the final
evaluation.

**Evaluation Note:** The execution success rate measures successful
response generation, not factual accuracy. These measurements are
based on individual evaluation runs and may vary across videos,
hardware configurations, and system workloads.

### Run the Evaluation

Ensure that the local LLM server is running.

```bash
python evaluate.py
```

Enter a YouTube video URL when prompted.

The evaluation script records response times, first-output latency,
streamed chunks, and execution status.

The current evaluation questions are designed for the podcast used
during development. They should be adapted when evaluating videos
on different topics.

---

## Development Environment

The application was developed and evaluated on a remote Linux
computing server with the following configuration:

| Component | Configuration |
|---|---|
| GPU | NVIDIA RTX 5000 Ada Generation |
| GPU Memory | 32 GB |
| Application Python Version | 3.11 |
| LLM | Qwen2.5-Coder-7B-Instruct |
| Inference Framework | vLLM |
| Maximum Model Context | 8192 tokens |
| LLM Server Port | 8001 |
| Application Port | 7861 |

---

## Project Highlights

- End-to-end Retrieval-Augmented Generation pipeline.
- Multilingual semantic retrieval with persistent vector storage.
- Local inference using an open-weight large language model.
- Timestamp-aware document processing.
- Context-dependent conversational question rewriting.
- Hierarchical summarization of long-form video transcripts.
- Real-time response streaming.
- Performance benchmarking and iterative prompt optimization.
- No paid LLM API dependency.

---

## Limitations

- Videos without accessible transcripts cannot currently be processed.
- Transcript quality depends on the available YouTube captions.
- YouTube may restrict transcript access from certain networks.
- Large language models may occasionally generate unsupported claims.
- Timestamp links identify relevant retrieved sections rather than
  independently verified sentence-level citations.
- Full-video summarization takes longer than standard question answering.
- Local inference requires sufficient computational resources.
- Temporary inference server disconnections may interrupt responses.
- Comprehensive multi-video accuracy benchmarking remains future work.
- The system processes transcripts rather than visual video content.

---

## Future Improvements

- Hybrid semantic and keyword retrieval.
- Cross-encoder reranking.
- Automated answer faithfulness evaluation.
- Improved hallucination detection.
- Support for audio transcription when captions are unavailable.
- Multi-video question answering.
- Streaming full-video summarization.
- Persistent conversation history.
- Docker-based deployment.
- Integration with additional open-weight language models.

---

## Author

**Deependra Soni**

M.Sc.–M.Tech Dual Degree  
Mathematics and Data & Computational Science  
Indian Institute of Technology Jodhpur

GitHub: [deependrasoni17](https://github.com/deependrasoni17)

---

## Acknowledgements

This project uses open-source tools and models from the Python,
Hugging Face, Qwen, LangChain, FAISS, vLLM, and Gradio ecosystems.

---

If you find this project useful, consider giving the repository
a star.
