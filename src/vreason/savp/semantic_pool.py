"""Per-image SigLIP index, deliberately independent of the prefill slots."""
import torch


class SemanticPool:
    def __init__(self, expert, views):
        self.names = list(views)
        self.proc, self.model, self.device = expert._load_siglip()
        batch = self.proc(images=[views[k][1] for k in self.names], return_tensors='pt')
        self.features = self._encode(self.model.get_image_features, batch)

    @torch.no_grad()
    def _encode(self, encode, batch):
        result = encode(**{k: v.to(self.device) for k, v in batch.items()})
        features = getattr(result, 'pooler_output', result)
        return torch.nn.functional.normalize(features.float(), dim=-1)

    def select(self, query):
        batch = self.proc(text=[query], truncation=True, padding='max_length', return_tensors='pt')
        query_vec = self._encode(self.model.get_text_features, batch)
        scores = dict(zip(self.names, (self.features @ query_vec.T).flatten().tolist()))
        return max(scores, key=lambda name: (scores[name], name == 'A')), scores
