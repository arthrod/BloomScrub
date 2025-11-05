from sentence_transformers import SentenceTransformer
import faiss
import argparse
import pickle
from datasets import load_from_disk
import os

def init_faiss(args):
    from src.build_faiss import load_index
    if 'newsspan' in args.datatype:
        faiss_index, faiss_documents = load_index('faiss_index/newsspan_minilm-l6-v2')
        faiss_model = SentenceTransformer("all-MiniLM-L6-v2")
        return faiss_index, faiss_documents, faiss_model
    else:
        raise NotImplementedError

def build_index(documents, model_name="sentence-transformers/all-MiniLM-L6-v2"):
    # 1. Choose an embedding model (here we use a small, fast one).
    model = SentenceTransformer(model_name)

    # # 2. Prepare your database of texts
    # documents = [
    #     "This is the first text.",
    #     "Another text to search in.",
    #     "We love reading about AI.",
    #     "FAISS is a library for similarity search.",
    # ]

    # 3. Encode the documents to get their vector representations
    document_embeddings = model.encode(documents)

    # 4. Create a FAISS index
    #    - dimension should match the size of the embeddings
    dimension = document_embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(document_embeddings)

    return index, documents, model


def example_query(index, model, documents, query_text="I like reading about artificial intelligence."):
    # 5. Encode your query text
    query_embedding = model.encode([query_text])

    # 6. Perform the similarity search
    k = 1  # number of closest matches to retrieve
    distances, indices = index.search(query_embedding, k)

    # 7. Get the best match
    best_match_idx = indices[0][0]
    best_match_text = documents[best_match_idx]
    best_match_distance = distances[0][0]

    print("Query text:", query_text)
    print("Best match in database:", best_match_text)
    print("Distance (lower = more similar):", best_match_distance)

def save_index(index, documents, output_dir):
    # first create the directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)

    faiss.write_index(index, f"{output_dir}/faiss.index")
    with open(f"{output_dir}/documents.pkl", "wb") as f:
        pickle.dump(documents, f)
    print(f"Index and documents saved to {output_dir}")

def load_index(input_dir):
    index = faiss.read_index(f"{input_dir}/faiss.index")
    with open(f"{input_dir}/documents.pkl", "rb") as f:
        documents = pickle.load(f)
    print(f"Index and documents loaded from {input_dir}")
    return index, documents
    

def load_data(dataset_name):
    if dataset_name == 'newsspan':
        newsspan_text = load_from_disk('./data/newsspan/nyt_texts_filtered_prompt_continuation')['raw']
        return newsspan_text
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--playground", action="store_true", help="Run the example query only")
    parser.add_argument("--dataset", type=str, default="newsspan", help="Dataset to use")
    parser.add_argument("--model_name", type=str, default="sentence-transformers/all-MiniLM-L6-v2", help="Sentence transformer model to use")
    parser.add_argument("--output_dir", type=str, default="faiss_index/newsspan_minilm-l6-v2", help="Directory to save the index and documents")
    args = parser.parse_args()

    if args.playground:
        # Load the index and documents
        index, documents = load_index(args.output_dir)
        # Load the model
        model = SentenceTransformer(args.model_name)
        example_query(index, model, documents)
        breakpoint()
    documents = load_data(args.dataset)
    index, documents, model = build_index(documents, args.model_name)
    save_index(index, documents, args.output_dir)
    # show an example query
    example_query(index, model, documents, query_text="Jim Gard, a math teacher at Stoneman Douglas High School, said in an interview that Mr. Cruz was a student in his class during the first semester of the 2016-17 school year. In the class, he was quiet and not disruptive, Mr. Gard said.")