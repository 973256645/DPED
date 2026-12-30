# -*- coding: utf-8 -*-
"""GRU4Rec trained with Rejuvenated Cross-Entropy Knowledge Distillation."""

from recbole.model.sequential_recommender.gru4rec import GRU4Rec
from sasrecrcekd import (
    _RCEKDStudentMixin,
)


class GRU4RecRCEKD(_RCEKDStudentMixin, GRU4Rec):
    """The original RecBole GRU4Rec optimized with CE plus RCE-KD.

    GRU4Rec's prediction state has ``embedding_size`` dimensions after its
    dense output layer.  RCE-KD operates on item logits, so it does not confuse
    that output size with the GRU's internal ``hidden_size``.
    """

    def __init__(self, config, dataset):
        GRU4Rec.__init__(self, config, dataset)
        self._init_rce_kd(config, dataset)
