import torch
from torch import nn

from mamba4rec import MambaLayer


class BehaviorConditionedMambaP3State2Layer(nn.Module):
    """
    P2-State1:
    Behavior-conditioned state modulation layer.

    Idea:
    - Keep the original Mamba transition mechanism unchanged.
    - Use behavior information to generate a lightweight condition.
    - Inject the condition before Mamba state updating.

    Compared with P1:
    P1:
        item_emb + behavior_emb -> Mamba

    P2-State1:
        item_emb + behavior_emb
                    +
              behavior_state
                    |
                    v
              conditioned Mamba
    """

    # def __init__(
    #     self,
    #     d_model,
    #     d_state,
    #     d_conv,
    #     expand,
    #     dropout,
    #     num_layers,
    # ):
    #     super(BehaviorConditionedMambaP3State2Layer, self).__init__()
    #
    #     self.mamba = MambaLayer(
    #         d_model=d_model,
    #         d_state=d_state,
    #         d_conv=d_conv,
    #         expand=expand,
    #         dropout=dropout,
    #         num_layers=num_layers,
    #     )
    #
    #     self.state_gate = nn.Linear(
    #         d_model,
    #         d_model
    #     )
    #
    #     self.scale = nn.Parameter(
    #         torch.tensor(0.1)
    #     )
    #
    #     self.dropout = nn.Dropout(dropout)
    def __init__(
            self,
            mamba_layer,
            hidden_size,
            dropout
    ):
        super().__init__()

        self.mamba = mamba_layer

        # Behavior-conditioned transition parameter modulation.
        # The behavior signal generates an adaptive delta condition.
        self.delta_proj = nn.Linear(
            hidden_size,
            hidden_size
        )

        # P3-State2: behavior-conditioned transition residual.
        # The behavior signal controls both modulation intensity and
        # transition-aware residual information.
        self.transition_proj = nn.Linear(
            hidden_size,
            hidden_size
        )

        self.delta_scale = nn.Parameter(
            torch.tensor(0.1)
        )

        self.transition_scale = nn.Parameter(
            torch.tensor(0.1)
        )

        self.dropout = nn.Dropout(dropout)





    def forward(self, x, behavior_state):
        """
        Args:
            x:
                item + behavior representation
                shape: [B, L, D]

            behavior_state:
                behavior condition representation
                shape: [B, L, D]
        """

        if x.shape != behavior_state.shape:
            raise ValueError(
                "Behavior state must have the same shape as input representation."
            )

# fix wrong
        device = next(self.parameters()).device
        x = x.to(device)
        behavior_state = behavior_state.to(device)

        # P3:
        # Behavior-conditioned delta modulation.
        # Behavior controls the update intensity before Mamba transition.
        delta_condition = self.delta_proj(
            behavior_state
        )

        delta_condition = torch.tanh(
            delta_condition
        )

        delta_gate = torch.sigmoid(delta_condition)

        transition_condition = self.transition_proj(
            behavior_state
        )

        transition_condition = torch.tanh(
            transition_condition
        )

        # P3-State2:
        # behavior provides an additional transition-aware residual signal.
        x = (
            x * (1 + self.delta_scale * delta_gate)
            + self.transition_scale * transition_condition
        )

        x = self.dropout(x)

        # Original Mamba transition
        x = self.mamba(x)

        return x
