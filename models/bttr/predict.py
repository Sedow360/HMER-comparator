import json
from pathlib import Path

import torch
import torchvision.transforms as T
from PIL import Image

from .model_def import HMERBTTRModel


MODEL_DIR = Path(__file__).resolve().parent
PROJECT_DIR = MODEL_DIR.parent.parent

CHECKPOINT_PATH = (
    MODEL_DIR / "hmer_bttr_best.pth"
)

VOCAB_PATH = PROJECT_DIR / "vocab.json"


class BTTRPredictor:
    def __init__(
        self,
        device=None,
        beam_width=5,
        len_penalty=0.7,
    ):
        self.device = device or torch.device(
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

        self.beam_width = beam_width
        self.len_penalty = len_penalty

        with open(
            VOCAB_PATH,
            "r",
            encoding="utf-8",
        ) as f:
            self.vocab = json.load(f)

        self.idx_to_token = {
            int(index): token
            for token, index in self.vocab.items()
        }

        self.pad_idx = self.vocab["<PAD>"]
        self.unk_idx = self.vocab["<UNK>"]
        self.sos_idx = self.vocab["<SOS>"]
        self.eos_idx = self.vocab["<EOS>"]

        self.model = HMERBTTRModel(
            vocab_size=len(self.vocab),
            pad_idx=self.pad_idx,
        )

        checkpoint = torch.load(
            CHECKPOINT_PATH,
            map_location=self.device,
        )

        if isinstance(checkpoint, dict):
            if "state_dict" in checkpoint:
                state_dict = checkpoint[
                    "state_dict"
                ]
            elif "model_state_dict" in checkpoint:
                state_dict = checkpoint[
                    "model_state_dict"
                ]
            else:
                state_dict = checkpoint
        else:
            state_dict = checkpoint

        state_dict = {
            key.removeprefix("module."): value
            for key, value in state_dict.items()
        }

        self.model.load_state_dict(
            state_dict
        )

        self.model.to(self.device)
        self.model.eval()

    def _preprocess(
        self,
        image: Image.Image,
    ):
        image = image.convert("L")

        original_width, original_height = (
            image.size
        )

        new_width = max(
            1,
            int(
                original_width
                * (80 / original_height)
            ),
        )

        new_width = min(
            new_width,
            640,
        )

        image = image.resize(
            (new_width, 80)
        )

        tensor = T.ToTensor()(image)

        tensor = T.Normalize(
            mean=[0.5],
            std=[0.5],
        )(tensor)

        if new_width < 640:
            padding = torch.zeros(
                1,
                80,
                640 - new_width,
                dtype=tensor.dtype,
            )

            tensor = torch.cat(
                [tensor, padding],
                dim=2,
            )

        return tensor.unsqueeze(0)

    def decode(
        self,
        token_ids,
    ):
        tokens = []

        for token_id in token_ids:
            token_id = int(token_id)

            if token_id in (
                self.sos_idx,
                self.pad_idx,
            ):
                continue

            if token_id == self.eos_idx:
                break

            tokens.append(
                self.idx_to_token.get(
                    token_id,
                    "<UNK>",
                )
            )

        return "".join(tokens)

    @torch.no_grad()
    def predict(
        self,
        image,
        max_len=150,
    ):
        """
        Args:
            image:
                PIL.Image

            max_len:
                Maximum number of generated decoder steps.

        Returns:
            list[str]
                One decoded expression. The list return type is kept
                compatible with the supplied baseline predictor.
        """

        tensor = self._preprocess(
            image
        ).to(self.device)

        token_sequence = self.model.predict(
            tensor,
            self.sos_idx,
            self.eos_idx,
            max_len=max_len,
            beam_width=self.beam_width,
            len_penalty=self.len_penalty,
        )

        return [
            self.decode(token_sequence[0])
        ]
