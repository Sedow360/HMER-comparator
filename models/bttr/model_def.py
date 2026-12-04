import math

import torch
import torch.nn as nn


class CNNEncoder(nn.Module):
    def __init__(self, out_channels=256):
        super().__init__()

        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64, 3, 1, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(64, 128, 3, 1, 1),
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(128, 256, 3, 1, 1),
            nn.BatchNorm2d(256),
            nn.ReLU(True),

            nn.Conv2d(256, 256, 3, 1, 1),
            nn.BatchNorm2d(256),
            nn.ReLU(True),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(256, out_channels, 3, 1, 1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(True),
        )

    def forward(self, x):
        return self.cnn(x)


class PositionalEncoding2D(nn.Module):
    def __init__(self, d_model):
        super().__init__()

        assert d_model % 2 == 0
        self.d_model = d_model

    def _sinusoid(self, length, dim, device):
        pos = torch.arange(
            length,
            device=device,
        ).unsqueeze(1).float()

        div = torch.exp(
            torch.arange(
                0,
                dim,
                2,
                device=device,
            ).float()
            * (
                -torch.log(
                    torch.tensor(
                        10000.0,
                        device=device,
                    )
                )
                / dim
            )
        )

        pe = torch.zeros(
            length,
            dim,
            device=device,
        )

        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)

        return pe

    def forward(self, feat):
        B, C, H, W = feat.shape

        half = C // 2

        pe_h = self._sinusoid(
            H,
            half,
            feat.device,
        )

        pe_w = self._sinusoid(
            W,
            half,
            feat.device,
        )

        pe_h = pe_h.unsqueeze(1).expand(
            H,
            W,
            half,
        )

        pe_w = pe_w.unsqueeze(0).expand(
            H,
            W,
            half,
        )

        pe = torch.cat(
            [pe_h, pe_w],
            dim=-1,
        )

        pe = pe.permute(
            2,
            0,
            1,
        ).unsqueeze(0)

        return feat + pe


class PositionalEncoding1D(nn.Module):
    """Sinusoidal positional encoding for decoder token positions."""

    def __init__(self, d_model, max_len=200):
        super().__init__()

        pe = torch.zeros(
            max_len,
            d_model,
        )

        position = torch.arange(
            0,
            max_len,
            dtype=torch.float,
        ).unsqueeze(1)

        div_term = torch.exp(
            torch.arange(
                0,
                d_model,
                2,
            ).float()
            * (-math.log(10000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(
            position * div_term
        )

        pe[:, 1::2] = torch.cos(
            position * div_term
        )

        self.register_buffer(
            "pe",
            pe.unsqueeze(0),
        )

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


class BTTRDecoder(nn.Module):
    def __init__(
        self,
        vocab_size,
        d_model=256,
        nhead=8,
        num_layers=4,
        dim_feedforward=1024,
        dropout=0.1,
        pad_idx=0,
    ):
        super().__init__()

        self.d_model = d_model
        self.pad_idx = pad_idx

        self.embedding = nn.Embedding(
            vocab_size,
            d_model,
            padding_idx=pad_idx,
        )

        nn.init.normal_(
            self.embedding.weight,
            0,
            d_model ** -0.5,
        )

        with torch.no_grad():
            self.embedding.weight[pad_idx].zero_()

        self.pos_enc = PositionalEncoding1D(
            d_model
        )

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )

        self.transformer_decoder = nn.TransformerDecoder(
            decoder_layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(d_model),
        )

        self.out = nn.Linear(
            d_model,
            vocab_size,
        )

    @staticmethod
    def generate_causal_mask(sz, device):
        return torch.triu(
            torch.full(
                (sz, sz),
                -1e4,
                device=device,
            ),
            diagonal=1,
        )

    def forward(
        self,
        tgt_tokens,
        memory,
        tgt_key_padding_mask=None,
    ):
        B, T = tgt_tokens.shape
        device = tgt_tokens.device

        tgt_emb = self.embedding(tgt_tokens)
        tgt_emb = tgt_emb * math.sqrt(self.d_model)
        tgt_emb = self.pos_enc(tgt_emb)

        causal_mask = self.generate_causal_mask(
            T,
            device,
        ).to(tgt_emb.dtype)

        decoded = self.transformer_decoder(
            tgt=tgt_emb,
            memory=memory,
            tgt_mask=causal_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
        )

        return self.out(decoded)

    @torch.no_grad()
    def greedy_decode(
        self,
        memory,
        bos_idx,
        eos_idx,
        max_len=150,
    ):
        device = memory.device
        B = memory.size(0)

        ys = torch.full(
            (B, 1),
            bos_idx,
            dtype=torch.long,
            device=device,
        )

        finished = torch.zeros(
            B,
            dtype=torch.bool,
            device=device,
        )

        for _ in range(max_len):
            logits = self.forward(
                ys,
                memory,
            )

            next_token = logits[:, -1].argmax(
                -1,
                keepdim=True,
            )

            ys = torch.cat(
                [ys, next_token],
                dim=1,
            )

            finished |= (
                next_token.squeeze(-1) == eos_idx
            )

            if finished.all():
                break

        return ys

    @torch.no_grad()
    def beam_search_decode(
        self,
        memory,
        bos_idx,
        eos_idx,
        beam_width=5,
        max_len=150,
        len_penalty=0.7,
    ):
        """
        Single-sample beam search.

        Returns:
            Tensor with shape (1, sequence_length).
        """
        device = memory.device

        assert memory.size(0) == 1, (
            "beam search here is single-sample only"
        )

        beams = [
            (
                torch.full(
                    (1, 1),
                    bos_idx,
                    dtype=torch.long,
                    device=device,
                ),
                0.0,
                False,
            )
        ]

        def norm_score(candidate):
            tokens, score, _ = candidate
            length = tokens.size(1)
            return score / (length ** len_penalty)

        for _ in range(max_len):
            candidates = []

            for tokens, score, finished in beams:
                if finished:
                    candidates.append(
                        (
                            tokens,
                            score,
                            True,
                        )
                    )
                    continue

                logits = self.forward(
                    tokens,
                    memory,
                )

                log_probs = torch.log_softmax(
                    logits[0, -1],
                    dim=-1,
                )

                topk_lp, topk_idx = log_probs.topk(
                    beam_width
                )

                for lp, idx in zip(
                    topk_lp.tolist(),
                    topk_idx.tolist(),
                ):
                    new_tokens = torch.cat(
                        [
                            tokens,
                            torch.full(
                                (1, 1),
                                idx,
                                dtype=torch.long,
                                device=device,
                            ),
                        ],
                        dim=1,
                    )

                    candidates.append(
                        (
                            new_tokens,
                            score + lp,
                            idx == eos_idx,
                        )
                    )

            candidates.sort(
                key=norm_score,
                reverse=True,
            )

            beams = candidates[:beam_width]

            if all(
                beam[2]
                for beam in beams
            ):
                break

        beams.sort(
            key=norm_score,
            reverse=True,
        )

        return beams[0][0]


class HMERBTTRModel(nn.Module):
    """
    CNN encoder + 2D positional encoding + BTTR Transformer decoder.

    The encoder follows the same architecture as the supplied
    HMERAttentionModel. The decoder uses parallel teacher-forced
    Transformer decoding during training and beam search during inference.
    """

    def __init__(
        self,
        vocab_size,
        pad_idx,
        encoder_dim=256,
        nhead=8,
        num_decoder_layers=4,
        dim_feedforward=1024,
        dropout=0.1,
    ):
        super().__init__()

        self.encoder = CNNEncoder(
            out_channels=encoder_dim
        )

        self.pos_enc = PositionalEncoding2D(
            encoder_dim
        )

        self.decoder = BTTRDecoder(
            vocab_size=vocab_size,
            d_model=encoder_dim,
            nhead=nhead,
            num_layers=num_decoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            pad_idx=pad_idx,
        )

        self.pad_idx = pad_idx

        self.mem_norm = nn.LayerNorm(
            encoder_dim
        )

    def encode(self, images):
        feats = self.encoder(images)
        feats = self.pos_enc(feats)

        B, C, H, W = feats.shape

        feats = feats.reshape(
            B,
            C,
            H * W,
        ).permute(
            0,
            2,
            1,
        )

        return self.mem_norm(feats)

    def forward(
        self,
        images,
        target_seq,
    ):
        memory = self.encode(images)

        decoder_input = target_seq[:, :-1]

        pad_mask = (
            decoder_input == self.pad_idx
        )

        return self.decoder(
            decoder_input,
            memory,
            tgt_key_padding_mask=pad_mask,
        )

    @torch.no_grad()
    def predict(
        self,
        images,
        sos_idx,
        eos_idx,
        max_len=150,
        beam_width=5,
        len_penalty=0.7,
    ):
        memory = self.encode(images)

        return self.decoder.beam_search_decode(
            memory,
            sos_idx,
            eos_idx,
            beam_width=beam_width,
            max_len=max_len,
            len_penalty=len_penalty,
        )
