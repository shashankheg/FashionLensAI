from PIL import Image

import torch
from transformers import (
    CLIPModel,
    CLIPProcessor
)


class FashionEmbedder:
    def __init__(
        self,
        model_name="openai/clip-vit-base-patch32"
    ):
        print("Loading CLIP model...")

        self.processor = CLIPProcessor.from_pretrained(
            model_name
        )

        self.model = CLIPModel.from_pretrained(
            model_name
        )

        self.model.eval()

        print(type(self.model))
        print("CLIP loaded successfully.")

    def get_image_embedding(
        self,
        image_path
    ):
        image = Image.open(
            image_path
        ).convert("RGB")

        inputs = self.processor(
            images=image,
            return_tensors="pt"
        )

        with torch.no_grad():

            vision_outputs = (
                self.model.vision_model(
                    pixel_values=inputs["pixel_values"]
                )
            )

            embedding = (
                vision_outputs.pooler_output
                .squeeze(0)
                .cpu()
                .numpy()
            )

        return embedding


if __name__ == "__main__":

    embedder = FashionEmbedder()

    test_image = (
        "data/images/15970.jpg"
    )

    vector = embedder.get_image_embedding(
        test_image
    )

    print(type(vector))
    print(f"Embedding Shape: {vector.shape}")