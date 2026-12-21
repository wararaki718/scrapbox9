import torch

from model import DecisionModel


def main() -> None:
    B = 1
    L = 10

    model = DecisionModel(
        vocab_size=10000,
        hidden_dim=128,
        num_heads=4,
        num_layers=2,
    )

    # Input sequence
    input_ids = torch.randint(
        0, 10000, (B, L)
    )

    # [MASK] positions for 3 options
    mask_positions = torch.tensor([
        [3, 6, 9]
    ])

    output = model(
        input_ids,
        mask_positions
    )
    print("Hidden states:", output["hidden_states"].shape)
    print("Option hidden:", output["option_hidden"].shape)
    print("Logits:", output["logits"].shape)
    print("Probabilities:", output["probabilities"])
    print("DONE")


if __name__ == "__main__":
    main()
