# Baatein AI

The AI assistant for [Baatein](https://github.com/AnshGaur28/Baatein), a live customer support chat.

**Today** this repo holds a small prototype: a chatbot that answers a question using only a help document (retrieval-augmented generation, RAG). It is not connected to Baatein yet.

**Next**, it will become an assistant that can answer shoppers and help them get things done. See [Planned](#planned).

## How the prototype works

1. Splits the help text in `data/dukaan-help.txt` into chunks.
2. Turns the chunks into OpenAI embeddings and stores them in Weaviate.
3. Finds the chunks closest to the question.
4. Asks GPT-3.5 Turbo to answer from those chunks only, and to apologise when the answer isn't there.

The sample text describes how ordering works in [Dukaan](https://github.com/AnshGaur28/Dukaan), a demo clothes shop.

Built with Python, FastAPI, LangChain, OpenAI and Weaviate.

## Run it

You need Python 3.12, an [OpenAI](https://platform.openai.com/) API key and a [Weaviate](https://weaviate.io/) cluster.

```sh
git clone https://github.com/AnshGaur28/Baatein-AI.git
cd Baatein-AI
python3.12 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then fill in the three values
uvicorn main:app --reload
```

Open http://localhost:8000. It asks the sample question "Can I cancel my order after it has shipped?" and returns the answer.

To use your own text, replace `data/dukaan-help.txt`. The question is set at the bottom of `main.py`.

## Known limits

- It answers one fixed question. There is no chat endpoint yet.
- It stores the help text in Weaviate again on every request.
- It uses the 2024 versions of LangChain and the Weaviate client.

## Planned

- **Live answers and actions with MCP**: look up orders, stock and products in Dukaan, and do simple tasks such as cancelling an order that hasn't shipped. The shopper confirms every action first.
- **Help articles with RAG**: the idea in this prototype, offered to the assistant as a search tool.
- **Handover**: pass the chat to a person in Baatein when the assistant isn't sure.
