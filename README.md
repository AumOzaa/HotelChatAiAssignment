# Hotel Support Bot - Assignment

A RAG-based chatbot for The Grand Royale Hotel that answers guest queries using Google Gemini AI and FAISS vector storage.

## Overview

This project implements a hotel support bot with the following capabilities:
- **Intent Classification**: Categorizes queries into booking inquiries, amenity questions, complaints, staff commands, or other
- **Vector Retrieval**: Uses FAISS for semantic search across a knowledge base of hotel information
- **Multi-language Support**: Responds in English, Hindi, and Hinglish
- **Guardrails**: Refuses to answer questions about prices, payment links, or information not in the knowledge base

## Features

- RAG (Retrieval-Augmented Generation) architecture
- FAISS vector database for fast similarity search
- Google Gemini AI for embeddings (text-embedding-001) and LLM (gemini-2.5-flash)
- Context-aware conversation history (last 4 turns)
- Automatic complaint/staff command escalation

## Setup

### 1. Create Virtual Environment

```bash
python3 -m venv stayChatAi
source stayChatAi/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Set API Key

```bash
export GEMINI_API_KEY="your-api-key-here"
```

Get your Gemini API key from [Google AI Studio](https://makersuite.google.com/app/apikey)

**Note**: The bot requires a valid API key to function. If `GEMINI_API_KEY` is not set, the script will fail to initialize.

## Running the Bot

```bash
python chat_gemini_model.py
```

Then interact with the bot in the terminal:
```
Customer: What time does the pool close?
Bot: The pool closes at 10:00 PM.
------------------------------------------------------------
Customer: /bye
```

## Usage Notes

- Type `/bye` to exit the chat
- The bot maintains conversation history for context awareness
- Queries are classified and routed appropriately (complaintsescalate to staff)
- The similarity threshold (0.35) filters out low-relevance results

## Knowledge Base Coverage

The bot knows about:
- Pool and breakfast timings
- Room options and pricing
- Booking rules and cancellation policies
- Dining and room service
- Amenities (gym, Wi-Fi, parking)
- Airport shuttles and location info
