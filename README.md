# YouTube Video Q&A

A web app that lets you load any YouTube video and have a conversation about it using Retrieval-Augmented Generation (RAG) and Claude AI.

## How it works

1. Paste a YouTube URL and click **Load Video**
2. The app fetches the transcript and splits it into chunks
3. When you ask a question, TF-IDF similarity finds the most relevant chunks
4. Claude answers using only those chunks — no hallucination, no web search
5. Ask as many follow-up questions as you want

Unlike a simple summarizer, this lets you have a real back-and-forth conversation about the video — ask about specific moments, concepts, or quotes.

## Demo

```
URL: https://www.youtube.com/watch?v=ydQj_dXWG_4
✓ Loaded — 4,231 words, 17 chunks

You: What is the core concept?
Bot: The video focuses on...

You: What examples did they give?
Bot: Several examples were mentioned...

You: Was the speaker optimistic?
Bot: Overall the tone was...
```

## Setup

```bash
git clone https://github.com/manoj39tammali/youtube-video-qa.git
cd youtube-video-qa
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Create a `.env` file:

```
ANTHROPIC_API_KEY=your_api_key_here
```

Get your API key at [console.anthropic.com](https://console.anthropic.com).

## Usage

```bash
python3 app.py
```

Then open [http://localhost:8083](http://localhost:8083) in your browser.

## How it differs from a summarizer

| Feature | Summarizer | This project |
|---|---|---|
| Output | One-time summary | Ongoing conversation |
| Questions | Fixed format | Anything you ask |
| Follow-ups | No | Yes |
| Use case | Quick overview | Deep understanding |

## Tech Stack

- [Anthropic Claude](https://anthropic.com) — AI question answering (claude-haiku-4-5)
- [youtube-transcript-api](https://github.com/jdepoix/youtube-transcript-api) — transcript extraction
- [scikit-learn](https://scikit-learn.org) — TF-IDF similarity for chunk retrieval
- [Flask](https://flask.palletsprojects.com) — web server
- [python-dotenv](https://github.com/theskumar/python-dotenv) — environment variables

## Topics

`python` `ai` `claude` `anthropic` `rag` `youtube` `qa` `flask` `llm` `transcript`
