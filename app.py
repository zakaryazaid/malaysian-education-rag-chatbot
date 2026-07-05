from flask import Flask, render_template, request
import pandas as pd
from haystack import Document, Pipeline
from haystack.components.embedders import SentenceTransformersDocumentEmbedder, SentenceTransformersTextEmbedder
from haystack.components.retrievers.in_memory import InMemoryEmbeddingRetriever
from haystack.components.builders.prompt_builder import PromptBuilder
from haystack.components.generators import HuggingFaceLocalGenerator
from haystack.components.preprocessors import DocumentSplitter
from haystack.document_stores.in_memory import InMemoryDocumentStore
import nltk
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Download necessary NLTK resources
nltk.download('punkt')

# Global pipeline
qa_pipeline = None

def load_documents(csv_path: str) -> list[Document]:
    """Load and deduplicate documents from CSV."""
    try:
        df = pd.read_csv(csv_path)
        df.drop_duplicates(subset=['content'], inplace=True)
        documents = [
            Document(content=str(row['content']), meta={'title': str(row['title'])})
            for _, row in df.iterrows()
            if pd.notna(row['content'])
        ]
        logger.info(f"{len(documents)} documents loaded from {csv_path}")
        return documents
    except Exception as e:
        logger.error(f"Error loading documents: {e}")
        return []

def initialize_haystack_pipeline() -> Pipeline:
    """Initialize the Haystack QA pipeline."""
    try:
        documents = load_documents('knowledge_base.csv')

        document_store = InMemoryDocumentStore()
        splitter = DocumentSplitter(split_by="sentence", split_length=8, split_overlap=1)
        splitter.warm_up()
        split_docs = splitter.run(documents)["documents"]

        doc_embedder = SentenceTransformersDocumentEmbedder(
            model="sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
        )
        doc_embedder.warm_up()
        embedded_docs = doc_embedder.run(split_docs)["documents"]
        document_store.write_documents(embedded_docs)

        text_embedder = SentenceTransformersTextEmbedder(
            model="sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
        )
        retriever = InMemoryEmbeddingRetriever(document_store=document_store)
        generator = HuggingFaceLocalGenerator(
            model="google/flan-t5-base",
            generation_kwargs={
                "min_length": 15,
                "max_length": 150,
                "no_repeat_ngram_size": 3,
                "num_beams": 4
            }
        )

        prompt_template = """
        Based on the following context, please answer the question concisely using only this information.
        Context:
        {% for doc in documents %}
          {{ doc.content }}
        {% endfor %}
        Question: {{ query }}
        Answer:
        """
        prompt_builder = PromptBuilder(template=prompt_template)

        pipeline = Pipeline()
        pipeline.add_component("text_embedder", text_embedder)
        pipeline.add_component("retriever", retriever)
        pipeline.add_component("prompt_builder", prompt_builder)
        pipeline.add_component("generator", generator)

        pipeline.connect("text_embedder.embedding", "retriever.query_embedding")
        pipeline.connect("retriever", "prompt_builder.documents")
        pipeline.connect("prompt_builder", "generator")

        logger.info("Pipeline initialized successfully.")
        return pipeline
    except Exception as e:
        logger.error(f"Failed to initialize pipeline: {e}")
        raise

# Initialize Flask app
app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/ask', methods=['POST'])
def ask():
    user_question = request.form['question']
    try:
        result = qa_pipeline.run({
            "text_embedder": {"text": user_question},
            "retriever": {"top_k": 5},
            "prompt_builder": {"query": user_question}
        })
        answer = result['generator']['replies'][0]
    except Exception as e:
        logger.error(f"Error during QA pipeline run: {e}")
        answer = "Maaf, sistem menghadapi masalah untuk menjawab soalan anda."

    return render_template('index.html', question=user_question, answer={"original": answer})

if __name__ == '__main__':
    logger.info("Starting the QA system...")
    qa_pipeline = initialize_haystack_pipeline()
    app.run(host="0.0.0.0", port=5000, debug=True)
