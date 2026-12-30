"""New GRU4Rec release adapter. See docs/PROVENANCE.md."""
from recbole.model.sequential_recommender.gru4rec import GRU4Rec
from sasrecrcedped import _DPEDMixin


class GRU4RecRCEDPED(_DPEDMixin, GRU4Rec):
    """Expose RecBole GRU4Rec's projected causal states to the shared DPED loss."""

    def _encode_all_positions(self, item_seq):
        inputs = self.emb_dropout(self.item_embedding(item_seq))
        hidden, _ = self.gru_layers(inputs)
        return self.dense(hidden)
