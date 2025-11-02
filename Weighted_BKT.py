from sentence_transformers import SentenceTransformer, util
import numpy as np
import sys
import os
from sentence_transformers import SentenceTransformer

def resource_path(relative_path):
    """ Get absolute path to resource, works for dev and PyInstaller """
    if hasattr(sys, '_MEIPASS'):
        return os.path.join(sys._MEIPASS, relative_path)
    return os.path.join(os.path.abspath("."), relative_path)

class SimpleWeightedBKT:
    def __init__(self, P_L0=0.05, P_T=0.2, P_G=0.3, P_S=0.1, lr=0.01):
        self.P_L0 = P_L0
        self.P_T = P_T
        self.P_G = P_G
        self.P_S = P_S
        self.lr = lr

    def forward(self, responses):
        preds, P_L = [], self.P_L0
        for correct in responses:
            P_C = P_L * (1 - self.P_S) + (1 - P_L) * self.P_G
            preds.append(P_C)
            if correct:
                num = P_L * (1 - self.P_S)
                denom = num + (1 - P_L) * self.P_G
            else:
                num = P_L * self.P_S
                denom = num + (1 - P_L) * (1 - self.P_G)
            P_L = (num / denom) + (1 - (num / denom)) * self.P_T
        return preds

    def cross_entropy(self, preds, targets):
        preds = np.clip(preds, 1e-5, 1 - 1e-5)
        return -np.mean([y * np.log(p) + (1 - y) * np.log(1 - p) for p, y in zip(preds, targets)])

    def train_weighted(self, task_data: dict, weights: dict, epochs=10):
        for _ in range(epochs):
            grads = {p: 0.0 for p in ['P_L0', 'P_T', 'P_G', 'P_S']}
            for task, responses in task_data.items():
                w = weights.get(task, 0)
                preds = self.forward(responses)
                loss = self.cross_entropy(preds, responses)
                for p in grads:
                    orig = getattr(self, p)
                    setattr(self, p, orig + 1e-4)
                    p_loss = self.cross_entropy(self.forward(responses), responses)
                    grads[p] += w * (p_loss - loss) / 1e-4
                    setattr(self, p, orig)
            for p in grads:
                updated = getattr(self, p) - self.lr * grads[p]
                setattr(self, p, np.clip(updated, 0.001, 0.999))

    def predict(self, history):
        preds = self.forward(history)
        return preds[-1]


class TaskSimilarityWeightedBKT:
    def __init__(self, K=3, lr=0.01):
        self.K = K
        self.lr = lr
        self.model = SimpleWeightedBKT(lr=lr)
        self.embedder = SentenceTransformer(resource_path('./local_sentence_transformer'))


    def _get_similarity_weights(self, task_data, target_task):
        descriptions = list(task_data.keys())
        embeddings = self.embedder.encode(descriptions, convert_to_tensor=True)
        idx = descriptions.index(target_task)
        sims = util.cos_sim(embeddings[idx], embeddings)[0].cpu().numpy()
        sims = [(descriptions[i], sims[i]) for i in range(len(descriptions)) if descriptions[i] != target_task]
        sims = sorted(sims, key=lambda x: x[1], reverse=True)[:self.K]
        weights = np.array([max(0, sim) for _, sim in sims])
        weights = weights / weights.sum() if weights.sum() > 0 else np.ones(len(sims)) / len(sims)
        return {desc: w for (desc, _), w in zip(sims, weights)}

    def train_on_target_task(self, task_data: dict, target_task: str, epochs=10):
        weights = self._get_similarity_weights(task_data, target_task)
        self.model.train_weighted(task_data, weights, epochs)

    def predict(self, history: list[int]):
        return self.model.predict(history)


