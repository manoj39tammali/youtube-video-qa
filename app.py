import os
from urllib.parse import urlparse, parse_qs

from flask import Flask, request, jsonify, render_template
from dotenv import load_dotenv
import anthropic
from youtube_transcript_api import YouTubeTranscriptApi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

load_dotenv(dotenv_path="../.env")

app = Flask(__name__)
client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

# In-memory store
transcript_chunks = []
video_title = ""


def extract_video_id(url: str) -> str:
    url = url.strip()
    if "youtube" not in url and "youtu.be" not in url and len(url) == 11:
        return url
    parsed = urlparse(url)
    if "youtube.com" in parsed.netloc:
        if parsed.path == "/watch":
            query = parse_qs(parsed.query)
            if "v" in query:
                return query["v"][0]
        if parsed.path.startswith("/shorts/"):
            return parsed.path.split("/shorts/")[1].split("/")[0]
    if "youtu.be" in parsed.netloc:
        return parsed.path.lstrip("/").split("?")[0]
    raise ValueError(f"Could not extract YouTube video ID from: {url}")


def get_transcript(video_url: str):
    video_id = extract_video_id(video_url)
    ytt_api = YouTubeTranscriptApi()
    transcript_items = ytt_api.fetch(video_id)
    full_text = " ".join(snippet.text for snippet in transcript_items)
    return video_id, full_text


def chunk_text(text, chunk_size=300, overlap=50):
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size - overlap):
        chunk = " ".join(words[i:i + chunk_size])
        if chunk.strip():
            chunks.append(chunk)
    return chunks


def find_relevant_chunks(question, chunks, top_k=4):
    vectorizer = TfidfVectorizer(stop_words='english')
    all_texts = chunks + [question]
    tfidf_matrix = vectorizer.fit_transform(all_texts)
    chunk_vectors = tfidf_matrix[:-1]
    question_vector = tfidf_matrix[-1]
    similarities = cosine_similarity(question_vector, chunk_vectors)[0]
    top_indices = similarities.argsort()[-top_k:][::-1]

    # For broad/vague questions with low similarity, return more chunks
    max_sim = similarities.max()
    if max_sim < 0.1:
        top_indices = similarities.argsort()[-8:][::-1]

    return [chunks[i] for i in top_indices]


def ask_claude(question, chunks):
    relevant = find_relevant_chunks(question, chunks)
    context = "\n\n---\n\n".join(relevant)
    message = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=1024,
        messages=[
            {
                "role": "user",
                "content": f"""You are a helpful assistant answering questions about a YouTube video transcript.
Use the transcript context below to answer. For broad questions like "what is the core concept" or "what is this about", synthesize an answer from the overall content.
If the answer truly isn't there, say so clearly.

Transcript context:
{context}

Question: {question}

Answer:"""
            }
        ]
    )
    return message.content[0].text


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/load", methods=["POST"])
def load_video():
    global transcript_chunks, video_title

    data = request.json
    url = data.get("url", "").strip()

    if not url:
        return jsonify({"error": "No URL provided"}), 400

    try:
        video_id, transcript = get_transcript(url)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception:
        return jsonify({"error": "Could not fetch transcript. The video may not have captions."}), 400

    transcript_chunks = chunk_text(transcript)
    video_title = f"youtube.com/watch?v={video_id}"

    return jsonify({
        "message": f"Transcript loaded successfully",
        "chunks": len(transcript_chunks),
        "words": len(transcript.split()),
        "video_id": video_id
    })


@app.route("/ask", methods=["POST"])
def ask():
    if not transcript_chunks:
        return jsonify({"error": "No video loaded yet. Please paste a YouTube URL first."}), 400

    data = request.json
    question = data.get("question", "").strip()

    if not question:
        return jsonify({"error": "No question provided"}), 400

    answer = ask_claude(question, transcript_chunks)
    return jsonify({"answer": answer})


if __name__ == "__main__":
    print("Starting YouTube Video Q&A at http://localhost:8083")
    app.run(debug=True, port=8083)
