"""
DistilBERT-based NER Model for Legal Entity Recognition
Lightweight and fast alternative to BERT
"""
import torch
import torch.nn as nn
from transformers import DistilBertForTokenClassification, AdamW
from tqdm import tqdm
import os


class LegalNERModel:
    def __init__(self, num_labels, model_name='distilbert-base-uncased', device='cpu'):
        self.device = device
        # Use DistilBERT instead of BERT - 40% smaller, 60% faster
        self.model = DistilBertForTokenClassification.from_pretrained(
            model_name,
            num_labels=num_labels,
            ignore_mismatched_sizes=True
        ).to(device)
        self.num_labels = num_labels
        print(f"   ✓ DistilBERT model loaded (66M parameters, ~250MB)")

    def train(self, train_data, epochs=5, learning_rate=2e-5, batch_size=8):
        """Train the model"""
        self.model.train()
        optimizer = AdamW(self.model.parameters(), lr=learning_rate)

        input_ids = train_data['input_ids'].to(self.device)
        attention_mask = train_data['attention_mask'].to(self.device)
        labels = train_data['labels'].to(self.device)

        num_samples = input_ids.size(0)

        print(f"\n🚀 Training DistilBERT Model...")
        print(f"   Samples: {num_samples}, Epochs: {epochs}, Batch Size: {batch_size}")
        print(f"   Memory efficient: ~40% smaller than BERT!")

        for epoch in range(epochs):
            total_loss = 0
            num_batches = 0

            # Create batches
            for i in tqdm(range(0, num_samples, batch_size), desc=f"Epoch {epoch + 1}/{epochs}"):
                batch_input_ids = input_ids[i:i + batch_size]
                batch_attention_mask = attention_mask[i:i + batch_size]
                batch_labels = labels[i:i + batch_size]

                optimizer.zero_grad()

                outputs = self.model(
                    input_ids=batch_input_ids,
                    attention_mask=batch_attention_mask,
                    labels=batch_labels
                )

                loss = outputs.loss
                loss.backward()
                optimizer.step()

                total_loss += loss.item()
                num_batches += 1

            avg_loss = total_loss / num_batches
            print(f"   Epoch {epoch + 1} - Loss: {avg_loss:.4f}")

        print("✅ Training completed!")

    def predict(self, input_ids, attention_mask):
        """Make predictions"""
        self.model.eval()

        with torch.no_grad():
            input_ids = input_ids.to(self.device)
            attention_mask = attention_mask.to(self.device)

            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

            predictions = torch.argmax(outputs.logits, dim=2)

        return predictions.cpu().numpy()

    def evaluate(self, test_data):
        """Evaluate the model"""
        self.model.eval()

        input_ids = test_data['input_ids'].to(self.device)
        attention_mask = test_data['attention_mask'].to(self.device)
        true_labels = test_data['labels'].numpy()

        with torch.no_grad():
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

            predictions = torch.argmax(outputs.logits, dim=2).cpu().numpy()

        return true_labels, predictions

    def save_model(self, path='outputs/distilbert_model.pt'):
        """Save model"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(self.model.state_dict(), path)
        print(f"✅ Model saved to {path}")

    def load_model(self, path='outputs/distilbert_model.pt'):
        """Load model"""
        if os.path.exists(path):
            self.model.load_state_dict(torch.load(path, map_location=self.device))
            print(f"✅ Model loaded from {path}")
            return True
        return False