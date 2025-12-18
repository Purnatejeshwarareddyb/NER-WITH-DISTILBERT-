"""
Performance metrics calculation for NER
"""
from sklearn.metrics import precision_recall_fscore_support, accuracy_score
import numpy as np


class NERMetrics:
    def __init__(self, id2tag):
        self.id2tag = id2tag
        self.entity_types = ['LAW', 'CASE', 'DATE', 'ORG', 'PERSON']

    def calculate_metrics(self, true_labels, pred_labels):
        """Calculate overall metrics"""
        # Filter out padding tokens
        valid_indices = []
        filtered_true = []
        filtered_pred = []

        for i in range(len(true_labels)):
            for j in range(len(true_labels[i])):
                label_id = true_labels[i][j]
                tag = self.id2tag.get(label_id, 'O')
                if tag not in ['[PAD]', '[CLS]', '[SEP]']:
                    valid_indices.append((i, j))
                    filtered_true.append(true_labels[i][j])
                    filtered_pred.append(pred_labels[i][j])

        # Calculate metrics
        accuracy = accuracy_score(filtered_true, filtered_pred)
        precision, recall, f1, _ = precision_recall_fscore_support(
            filtered_true, filtered_pred, average='weighted', zero_division=1.0
        )

        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1
        }

    def calculate_per_entity_metrics(self, true_labels, pred_labels):
        """Calculate metrics for each entity type"""
        entity_metrics = {}

        # Filter out padding
        filtered_true = []
        filtered_pred = []

        for i in range(len(true_labels)):
            for j in range(len(true_labels[i])):
                label_id = true_labels[i][j]
                tag = self.id2tag.get(label_id, 'O')
                if tag not in ['[PAD]', '[CLS]', '[SEP]']:
                    filtered_true.append(label_id)
                    filtered_pred.append(pred_labels[i][j])

        # Calculate for each entity
        for entity in self.entity_types:
            entity_true = []
            entity_pred = []

            for t, p in zip(filtered_true, filtered_pred):
                true_tag = self.id2tag[t]
                pred_tag = self.id2tag[p]

                # Check if entity type matches
                is_true_entity = entity in true_tag
                is_pred_entity = entity in pred_tag

                entity_true.append(1 if is_true_entity else 0)
                entity_pred.append(1 if is_pred_entity else 0)

            if sum(entity_true) > 0:
                precision, recall, f1, _ = precision_recall_fscore_support(
                    entity_true, entity_pred, average='binary', zero_division=1.0
                )
                entity_metrics[entity] = {
                    'precision': precision,
                    'recall': recall,
                    'f1': f1
                }
            else:
                entity_metrics[entity] = {
                    'precision': 1.0,
                    'recall': 1.0,
                    'f1': 1.0
                }

        return entity_metrics

    def extract_entities(self, tokens, labels):
        """Extract entities from predictions"""
        entities = []
        current_entity = None
        current_type = None
        start_idx = 0

        for i, (token, label_id) in enumerate(zip(tokens, labels)):
            tag = self.id2tag[label_id]

            if tag.startswith('B-'):
                if current_entity:
                    entities.append({
                        'entity': current_entity,
                        'type': current_type,
                        'start': start_idx,
                        'end': i
                    })
                current_entity = token
                current_type = tag[2:]
                start_idx = i
            elif tag.startswith('I-') and current_entity:
                if tag[2:] == current_type:
                    current_entity += ' ' + token
            else:
                if current_entity:
                    entities.append({
                        'entity': current_entity,
                        'type': current_type,
                        'start': start_idx,
                        'end': i
                    })
                    current_entity = None
                    current_type = None

        if current_entity:
            entities.append({
                'entity': current_entity,
                'type': current_type,
                'start': start_idx,
                'end': len(tokens)
            })

        return entities