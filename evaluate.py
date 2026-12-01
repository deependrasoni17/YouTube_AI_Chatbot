import json
import time
from pathlib import Path
from datetime import datetime

from chatbot import create_chain, stream_answer
from build_index import extract_video_id


# Step 1: Evaluation questions
TEST_CASES = [
    {
        "category": "Factual Question",
        "question": "What is the shadow economy?"
    },
    {
        "category": "Conversation Memory",
        "question": "Explain it in more detail."
    },
    {
        "category": "Conceptual Question",
        "question": "How does economic inequality influence black markets?"
    },
    {
        "category": "Information Retrieval",
        "question": "What examples of underground markets are discussed?"
    },
    {
        "category": "Reasoning",
        "question": "How does the shadow economy affect global trade?"
    },
    {
        "category": "Out-of-context Question",
        "question": "Explain the architecture of the ResNet-50 neural network."
    },
    {
        "category": "Full Video Summarization",
        "question": "Summarize this video."
    },
    {
        "category": "Greeting",
        "question": "Hello"
    }
]


# Step 2: Evaluate a single question
def evaluate_question(question, chain, history):

    start_time = time.perf_counter()

    first_output_time = None
    answer = ""
    total_chunks = 0

    for chunk in stream_answer(question, chain, history):

        if not chunk:
            continue

        if first_output_time is None:
            first_output_time = (
                time.perf_counter() - start_time
            )

        answer += chunk
        total_chunks += 1

        print(chunk, end="", flush=True)

    total_time = time.perf_counter() - start_time

    return {
        "question": question,
        "answer": answer,
        "first_output_seconds": (
            round(first_output_time, 3)
            if first_output_time is not None
            else None
        ),
        "total_response_seconds": round(total_time, 3),
        "streamed_chunks": total_chunks,
        "answer_words": len(answer.split()),
        "timestamp_links_present": (
            "**Relevant video sections:**" in answer
        ),
        "status": "Success" if answer.strip() else "Empty"
    }


# Step 3: Run complete evaluation
def run_evaluation(url):

    video_id = extract_video_id(url)

    print("\nLoading video index...")

    loading_start = time.perf_counter()

    chain = create_chain(video_id)

    loading_time = time.perf_counter() - loading_start

    print(f"Video loading time: {loading_time:.3f} seconds")

    history = []
    results = []

    for i, test in enumerate(TEST_CASES, start=1):

        print("\n" + "=" * 70)
        print(f"Test {i}/{len(TEST_CASES)}")
        print("Category:", test["category"])
        print("Question:", test["question"])
        print("=" * 70)

        # Independent tests, except conversation memory
        if test["category"] != "Conversation Memory":
            history = []

        try:

            result = evaluate_question(
                test["question"],
                chain,
                history
            )

            result["category"] = test["category"]

            results.append(result)

            history.extend([
                {
                    "role": "user",
                    "content": test["question"]
                },
                {
                    "role": "assistant",
                    "content": result["answer"]
                }
            ])

            print("\n\nPerformance:")
            print(
                "First output:",
                result["first_output_seconds"],
                "seconds"
            )
            print(
                "Total response:",
                result["total_response_seconds"],
                "seconds"
            )
            print(
                "Streamed chunks:",
                result["streamed_chunks"]
            )

        except Exception as e:

            print("\nError:", e)

            results.append({
                "category": test["category"],
                "question": test["question"],
                "status": "Failed",
                "error": str(e)
            })

    # Step 4: Calculate execution statistics
    successful = [
        result for result in results
        if result["status"] == "Success"
    ]

    average_time = (
        sum(
            r["total_response_seconds"]
            for r in successful
        ) / len(successful)
        if successful else 0
    )

    report = {
        "video_id": video_id,
        "evaluation_date": datetime.now().isoformat(),
        "video_loading_seconds": round(loading_time, 3),
        "total_tests": len(TEST_CASES),
        "successful_tests": len(successful),
        "execution_success_rate": round(
            100 * len(successful) / len(TEST_CASES), 2
        ),
        "average_response_seconds": round(average_time, 3),
        "results": results
    }

    # Step 5: Save evaluation report
    output_dir = (
        Path(__file__).resolve().parent
        / "evaluation_results"
    )

    output_dir.mkdir(exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    output_file = (
        output_dir / f"evaluation_{video_id}_{timestamp}.json"
    )

    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )

    # Step 6: Print final results
    print("\n" + "=" * 70)
    print("EVALUATION COMPLETED")
    print("=" * 70)

    print("Total tests:", report["total_tests"])
    print("Successful tests:", report["successful_tests"])
    print(
        "Execution success rate:",
        report["execution_success_rate"],
        "%"
    )
    print(
        "Average response time:",
        report["average_response_seconds"],
        "seconds"
    )
    print("Report saved at:", output_file)


if __name__ == "__main__":

    url = input("Enter YouTube URL or video ID: ")

    run_evaluation(url)