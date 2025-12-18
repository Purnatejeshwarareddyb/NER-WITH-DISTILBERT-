"""
Data preprocessing utilities for Legal NER with DistilBERT
"""
import torch
from transformers import DistilBertTokenizerFast


class NERDataProcessor:
    def __init__(self, model_name='distilbert-base-uncased'):
        # Use Fast tokenizer for word_ids() support
        self.tokenizer = DistilBertTokenizerFast.from_pretrained(model_name)
        self.tag2id = {
            'O': 0,
            'B-LAW': 1,
            'I-LAW': 2,
            'B-CASE': 3,
            'I-CASE': 4,
            'B-DATE': 5,
            'I-DATE': 6,
            'B-ORG': 7,
            'I-ORG': 8,
            'B-PERSON': 9,
            'I-PERSON': 10,
            '[PAD]': 11,
            '[CLS]': 12,
            '[SEP]': 13
        }
        self.id2tag = {v: k for k, v in self.tag2id.items()}

    def read_data(self, file_path):
        """Read IOB format data"""
        sentences = []
        current_sent = []

        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    parts = line.split()
                    if len(parts) == 2:
                        current_sent.append(parts)
                else:
                    if current_sent:
                        sentences.append(current_sent)
                        current_sent = []

        if current_sent:
            sentences.append(current_sent)

        return sentences

    def prepare_data(self, sentences, max_len=128):
        """Prepare data for DistilBERT"""
        all_input_ids = []
        all_attention_masks = []
        all_labels = []

        for sent in sentences:
            tokens = [token for token, _ in sent]
            labels = [tag for _, tag in sent]

            # Tokenize with Fast tokenizer
            encoded = self.tokenizer(
                tokens,
                is_split_into_words=True,
                padding='max_length',
                truncation=True,
                max_length=max_len,
                return_tensors='pt'
            )

            # Align labels with tokens using word_ids()
            word_ids = encoded.word_ids()
            label_ids = []

            for word_id in word_ids:
                if word_id is None:
                    label_ids.append(self.tag2id['[PAD]'])
                else:
                    label_ids.append(self.tag2id.get(labels[word_id], self.tag2id['O']))

            all_input_ids.append(encoded['input_ids'].squeeze(0))
            all_attention_masks.append(encoded['attention_mask'].squeeze(0))
            all_labels.append(torch.tensor(label_ids))

        return {
            'input_ids': torch.stack(all_input_ids),
            'attention_mask': torch.stack(all_attention_masks),
            'labels': torch.stack(all_labels)
        }

    def prepare_text_for_prediction(self, text, max_len=128):
        """Prepare plain text for prediction"""
        tokens = text.split()

        encoded = self.tokenizer(
            tokens,
            is_split_into_words=True,
            padding='max_length',
            truncation=True,
            max_length=max_len,
            return_tensors='pt'
        )

        return encoded, tokens