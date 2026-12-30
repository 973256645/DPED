import torch
from torch import nn

from recbole.model.abstract_recommender import SequentialRecommender
from recbole.model.loss import BPRLoss

from behavior_conditioned_mamba_p3_state2 import BehaviorConditionedMambaP3State2Layer

from mamba4rec import MambaLayer


class Mamba4RecBehaviorP3State2(SequentialRecommender):
    """
    P2-State1:
    Behavior-conditioned state modulation for Mamba4Rec.

    Difference from P1:
    - P1: item_embedding + behavior_embedding -> original Mamba
    - P2-State1: behavior embedding generates a state condition,
      which is injected into Mamba state transition through
      BehaviorConditionedMambaLayer.
    """

    def __init__(self, config, dataset):
        super(Mamba4RecBehaviorP3State2, self).__init__(config, dataset)

        self.hidden_size = config["hidden_size"]
        self.loss_type = config["loss_type"]
        self.num_layers = config["num_layers"]
        self.dropout_prob = config["dropout_prob"]

        self.d_state = config["d_state"]
        self.d_conv = config["d_conv"]
        self.expand = config["expand"]

        self.behavior_seq_field = config["BEHAVIOR_SEQ_FIELD"]
        self._check_behavior_fields(dataset)

        self.n_behaviors = dataset.num(self.behavior_seq_field)

        self.item_embedding = nn.Embedding(
            self.n_items,
            self.hidden_size,
            padding_idx=0
        )

        self.behavior_embedding = nn.Embedding(
            self.n_behaviors,
            self.hidden_size,
            padding_idx=0
        )

        # Generate behavior condition for state modulation
        self.behavior_state_proj = nn.Linear(
            self.hidden_size,
            self.hidden_size
        )

        self.behavior_state_scale = nn.Parameter(
            torch.tensor(
                config["behavior_state_scale"],  # no get
                dtype=torch.float
            )
        )

        self.LayerNorm = nn.LayerNorm(
            self.hidden_size,
            eps=1e-12
        )

        self.dropout = nn.Dropout(
            self.dropout_prob
        )

        # self.mamba_layers = nn.ModuleList([
        #     BehaviorConditionedMambaP3State2Layer(
        #         d_model=self.hidden_size,
        #         d_state=self.d_state,
        #         d_conv=self.d_conv,
        #         expand=self.expand,
        #         dropout=self.dropout_prob,
        #         num_layers=self.num_layers,
        #     )
        #     for _ in range(self.num_layers)
        # ])
        self.mamba_layers = nn.ModuleList([
            BehaviorConditionedMambaP3State2Layer(
                MambaLayer(
                    d_model=self.hidden_size,
                    d_state=self.d_state,
                    d_conv=self.d_conv,
                    expand=self.expand,
                    dropout=self.dropout_prob,
                    num_layers=self.num_layers,
                ),
                self.hidden_size,
                self.dropout_prob
            )
            for _ in range(self.num_layers)
        ])





        if self.loss_type == "BPR":
            self.loss_fct = BPRLoss()
        elif self.loss_type == "CE":
            self.loss_fct = nn.CrossEntropyLoss()
        else:
            raise NotImplementedError(
                "Make sure 'loss_type' in ['BPR', 'CE']!"
            )

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=0.02)

        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)

        if isinstance(module, nn.Linear) and module.bias is not None:
            module.bias.data.zero_()

    def _check_behavior_fields(self, dataset):
        available_fields = set()

        if hasattr(dataset, "fields"):
            available_fields.update(dataset.fields())

        for attr in (
            "field2type",
            "field2id_token",
            "field2token_id",
            "field2seqlen"
        ):
            value = getattr(dataset, attr, None)
            if isinstance(value, dict):
                available_fields.update(value.keys())

        if self.behavior_seq_field not in available_fields:
            raise ValueError(
                f"Missing behavior sequence field: {self.behavior_seq_field}"
            )

    def _get_behavior_seq(self, interaction):
        return interaction[self.behavior_seq_field]

    def _get_sequence_inputs(self, interaction):
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        behavior_seq = self._get_behavior_seq(interaction)

        if item_seq.shape != behavior_seq.shape:
            raise ValueError(
                "Behavior sequence must be aligned with item sequence."
            )

        return item_seq, item_seq_len, behavior_seq

    def forward(self, item_seq, item_seq_len, behavior_seq):

# fix wrong RuntimeError: Expected all tensors to be on the same device, but found at least two devices,
# # cpu and cuda:0! (when checking argument for argument index in method wrapper_CUDA__index_select)
        device = self.item_embedding.weight.device
        item_seq = item_seq.to(device)
        item_seq_len = item_seq_len.to(device)
        behavior_seq = behavior_seq.to(device)


        item_emb = self.item_embedding(item_seq)
        behavior_emb = self.behavior_embedding(behavior_seq)

        # Keep item-behavior representation as P1 input
        input_emb = item_emb + behavior_emb

        # Generate behavior state condition
        behavior_state = self.behavior_state_proj(
            behavior_emb
        )

        behavior_state = (
            self.behavior_state_scale *
            behavior_state
        )

        input_emb = self.dropout(input_emb)
        input_emb = self.LayerNorm(input_emb)

        for layer in self.mamba_layers:
            input_emb = layer(
                input_emb,
                behavior_state
            )

        seq_output = self.gather_indexes(
            input_emb,
            item_seq_len - 1
        )

        return seq_output

    def calculate_loss(self, interaction):

        item_seq, item_seq_len, behavior_seq = self._get_sequence_inputs(
            interaction
        )

        seq_output = self.forward(
            item_seq,
            item_seq_len,
            behavior_seq
        )

        device = self.item_embedding.weight.device
        pos_items = interaction[self.POS_ITEM_ID].to(device)

        if self.loss_type == "BPR":

            neg_items = interaction[self.NEG_ITEM_ID].to(device)

            pos_items_emb = self.item_embedding(pos_items)
            neg_items_emb = self.item_embedding(neg_items)

            pos_score = torch.sum(
                seq_output * pos_items_emb,
                dim=-1
            )

            neg_score = torch.sum(
                seq_output * neg_items_emb,
                dim=-1
            )

            return self.loss_fct(
                pos_score,
                neg_score
            )

        else:

            test_item_emb = self.item_embedding.weight

            logits = torch.matmul(
                seq_output,
                test_item_emb.transpose(0, 1)
            )

            return self.loss_fct(
                logits,
                pos_items
            )

    def predict(self, interaction):

        item_seq, item_seq_len, behavior_seq = self._get_sequence_inputs(
            interaction
        )

        device = self.item_embedding.weight.device
        test_item = interaction[self.ITEM_ID].to(device)

        seq_output = self.forward(
            item_seq,
            item_seq_len,
            behavior_seq
        )

        test_item_emb = self.item_embedding(test_item)

        return torch.mul(
            seq_output,
            test_item_emb
        ).sum(dim=1)

    def full_sort_predict(self, interaction):

        item_seq, item_seq_len, behavior_seq = self._get_sequence_inputs(
            interaction
        )

        seq_output = self.forward(
            item_seq,
            item_seq_len,
            behavior_seq
        )

        test_items_emb = self.item_embedding.weight

        return torch.matmul(
            seq_output,
            test_items_emb.transpose(0, 1)
        )

    # def get_transition_scale(self):
    #     scales = []
    #
    #     for layer in self.mamba_layers:
    #         scales.append(
    #             layer.transition_scale.item()
    #         )
    #
    #     return scales

    def get_state2_scales(self):
        scales = []

        for layer in self.mamba_layers:
            scales.append(
                layer.delta_scale.item()
            )

        return scales
