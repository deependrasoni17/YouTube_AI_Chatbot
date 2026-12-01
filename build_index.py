import re
from pathlib import Path
from bisect import bisect_right
from functools import lru_cache
from urllib.parse import urlparse, parse_qs

from youtube_transcript_api import YouTubeTranscriptApi
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


BASE_DIR = Path(__file__).resolve().parent


# Step 1: Extract video ID
def extract_video_id(url):

    url = url.strip()

    if re.fullmatch(r"[a-zA-Z0-9_-]{11}", url):
        return url

    parsed_url = urlparse(url)
    video_id = None

    if parsed_url.hostname == "youtu.be":
        video_id = parsed_url.path.strip("/").split("/")[0]

    elif parsed_url.hostname in (
        "youtube.com",
        "www.youtube.com",
        "m.youtube.com"
    ):

        if parsed_url.path == "/watch":
            video_id = parse_qs(
                parsed_url.query
            ).get("v", [None])[0]

        elif parsed_url.path.startswith(
            ("/shorts/", "/live/", "/embed/")
        ):
            video_id = parsed_url.path.split("/")[2]

    if video_id and re.fullmatch(
        r"[a-zA-Z0-9_-]{11}", video_id
    ):
        return video_id

    raise ValueError("Invalid YouTube URL or video ID.")


# Step 2: Initialize embedding model
@lru_cache(maxsize=1)
def get_embeddings():

    return HuggingFaceEmbeddings(
        model_name="intfloat/multilingual-e5-small",
        model_kwargs={"device": "cpu"},
        encode_kwargs={
            "normalize_embeddings": True,
            "prompt": "passage: "
        },
        query_encode_kwargs={
            "normalize_embeddings": True,
            "prompt": "query: "
        }
    )


# Step 3: Create chunks with timestamps
def create_timestamped_chunks(transcript_list, video_id):

    text_parts = []
    offsets = []
    segments = []

    current_position = 0

    for segment in transcript_list:

        text = segment.text.strip()

        if not text:
            continue

        offsets.append(current_position)
        segments.append(segment)
        text_parts.append(text)

        current_position += len(text) + 1

    transcript = " ".join(text_parts)

    if not transcript.strip():
        raise ValueError("Transcript is empty.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        add_start_index=True
    )

    chunks = splitter.create_documents([transcript])

    for i, doc in enumerate(chunks):

        start_char = doc.metadata["start_index"]

        if start_char < 0:
            raise ValueError("Could not locate transcript chunk.")

        end_char = start_char + len(doc.page_content) - 1

        start_segment = bisect_right(
            offsets, start_char
        ) - 1

        end_segment = bisect_right(
            offsets, end_char
        ) - 1

        start_time = segments[start_segment].start

        end_time = max(
            segment.start + segment.duration
            for segment in segments[
                start_segment:end_segment + 1
            ]
        )

        doc.metadata.update({
            "video_id": video_id,
            "chunk_id": i,
            "start_time": float(start_time),
            "end_time": float(end_time),
            "source": (
                f"https://www.youtube.com/watch?v={video_id}"
                f"&t={int(start_time)}s"
            )
        })

    print("Total characters:", len(transcript))
    print("Total chunks:", len(chunks))

    return chunks


# Step 4: Build or reuse FAISS index
def build_index(video_id):

    video_id = extract_video_id(video_id)

    # Separate folder for timestamp-enabled indexes
    index_path = BASE_DIR / "faiss_index_v2" / video_id

    if (
        (index_path / "index.faiss").is_file()
        and (index_path / "index.pkl").is_file()
    ):
        print("Existing timestamp-enabled vector store found.")
        return index_path

    # Fetch transcript
    transcript_list = YouTubeTranscriptApi().fetch(
        video_id,
        languages=["hi", "en"]
    )

    print("Transcript fetched successfully.")

    # Create chunks with timestamp metadata
    chunks = create_timestamped_chunks(
        transcript_list,
        video_id
    )

    # Initialize embedding model
    embeddings = get_embeddings()

    # Create vector store
    vector_store = FAISS.from_documents(
        chunks,
        embeddings
    )

    print("Total vectors:", vector_store.index.ntotal)
    print("Embedding dimension:", vector_store.index.d)

    # Save index
    vector_store.save_local(str(index_path))

    print("Timestamp-enabled vector store saved successfully.")

    # Verify metadata
    print("\nFirst chunk metadata:")
    print(chunks[0].metadata)

    return index_path


# Step 5: Independent testing
if __name__ == "__main__":

    url = input("Enter YouTube URL or video ID: ")

    try:
        video_id = extract_video_id(url)

        print("Video ID:", video_id)

        index_path = build_index(video_id)

        print("Index location:", index_path)

    except Exception as e:
        print("Error:", e)