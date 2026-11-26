import pickle

import faiss
import numpy as np

from src.embedder import FashionEmbedder


class FashionRetriever:
    def __init__(
        self,
        index_path="vectorstore/fashion.index",
        metadata_path="vectorstore/metadata.pkl"
    ):
        print("Loading FAISS index...")

        self.index = faiss.read_index(
            index_path
        )

        print(
            f"Indexed vectors: {self.index.ntotal}"
        )

        with open(
            metadata_path,
            "rb"
        ) as f:
            self.metadata = pickle.load(f)

        self.embedder = FashionEmbedder()

    def search(
        self,
        image_path,
        top_k=5
    ):
        query_embedding = (
            self.embedder.get_image_embedding(
                image_path
            )
        )

        query_embedding = np.array(
            [query_embedding],
            dtype=np.float32
        )

        distances, indices = (
            self.index.search(
                query_embedding,
                top_k
            )
        )

        results = []

        for distance, idx in zip(
            distances[0],
            indices[0]
        ):
            item = self.metadata[idx]

            item = item.copy()

            item["distance"] = float(
                distance
            )

            results.append(
                item
            )

        return results


if __name__ == "__main__":

    retriever = FashionRetriever()

    query_image = (
        "data/images/15970.jpg"
    )

    results = retriever.search(
        query_image,
        top_k=5
    )

    print("\nTop Matches:\n")

    for result in results:

        print(
            f"Product: {result['product']}"
        )

        print(
            f"Color: {result['color']}"
        )

        print(
            f"Category: {result['category']}"
        )

        print(
            f"Distance: {result['distance']:.4f}"
        )
        
        print("-" * 50)