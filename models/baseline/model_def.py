import torch
import torch.nn as nn
import torch.nn.functional as F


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


class Attention(nn.Module):
    def __init__(
        self,
        encoder_dim,
        decoder_dim,
        attn_dim=256,
    ):
        super().__init__()

        self.enc_proj = nn.Linear(
            encoder_dim,
            attn_dim,
        )

        self.dec_proj = nn.Linear(
            decoder_dim,
            attn_dim,
        )

        self.energy = nn.Linear(
            attn_dim,
            1,
        )

    def forward(
        self,
        encoder_feats,
        decoder_hidden,
    ):
        enc = self.enc_proj(
            encoder_feats
        )

        dec = self.dec_proj(
            decoder_hidden
        ).unsqueeze(1)

        scores = self.energy(
            torch.tanh(enc + dec)
        ).squeeze(-1)

        weights = F.softmax(
            scores,
            dim=1,
        )

        context = torch.bmm(
            weights.unsqueeze(1),
            encoder_feats,
        ).squeeze(1)

        return context, weights


class AttnDecoder(nn.Module):
    def __init__(
        self,
        vocab_size,
        embed_dim=128,
        encoder_dim=256,
        decoder_dim=512,
    ):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            embed_dim,
        )

        self.attention = Attention(
            encoder_dim,
            decoder_dim,
        )

        self.gru = nn.GRUCell(
            embed_dim + encoder_dim,
            decoder_dim,
        )

        self.out = nn.Linear(
            decoder_dim
            + encoder_dim
            + embed_dim,
            vocab_size,
        )

        self.init_h = nn.Linear(
            encoder_dim,
            decoder_dim,
        )

        self.decoder_dim = decoder_dim

    def init_hidden(self, encoder_feats):
        return torch.tanh(
            self.init_h(
                encoder_feats.mean(dim=1)
            )
        )

    def forward_step(
        self,
        prev_token,
        hidden,
        encoder_feats,
    ):
        embed = self.embedding(
            prev_token
        )

        context, attn_weights = self.attention(
            encoder_feats,
            hidden,
        )

        gru_input = torch.cat(
            [embed, context],
            dim=1,
        )

        hidden = self.gru(
            gru_input,
            hidden,
        )

        logits = self.out(
            torch.cat(
                [hidden, context, embed],
                dim=1,
            )
        )

        return (
            logits,
            hidden,
            attn_weights,
        )

    def forward(
        self,
        encoder_feats,
        target_seq,
        teacher_forcing_ratio=1.0,
    ):
        B, T = target_seq.shape

        hidden = self.init_hidden(
            encoder_feats
        )

        outputs = []

        input_token = target_seq[:, 0]

        for t in range(1, T):
            logits, hidden, _ = self.forward_step(
                input_token,
                hidden,
                encoder_feats,
            )

            outputs.append(logits)

            use_teacher = (
                torch.rand(1).item()
                < teacher_forcing_ratio
            )

            input_token = (
                target_seq[:, t]
                if use_teacher
                else logits.argmax(dim=1)
            )

        return torch.stack(
            outputs,
            dim=1,
        )

    @torch.no_grad()
    def greedy_decode(
        self,
        encoder_feats,
        sos_idx,
        eos_idx,
        max_len=150,
    ):
        B = encoder_feats.size(0)
        device = encoder_feats.device

        hidden = self.init_hidden(
            encoder_feats
        )

        input_token = torch.full(
            (B,),
            sos_idx,
            dtype=torch.long,
            device=device,
        )

        results = [
            []
            for _ in range(B)
        ]

        finished = torch.zeros(
            B,
            dtype=torch.bool,
            device=device,
        )

        for _ in range(max_len):
            (
                logits,
                hidden,
                _,
            ) = self.forward_step(
                input_token,
                hidden,
                encoder_feats,
            )

            next_token = logits.argmax(
                dim=1
            )

            for i in range(B):
                if not finished[i]:
                    token = next_token[i].item()

                    results[i].append(token)

                    if token == eos_idx:
                        finished[i] = True

            if finished.all():
                break

            input_token = next_token

        return results


class HMERAttentionModel(nn.Module):
    def __init__(
        self,
        vocab_size,
        encoder_dim=256,
        decoder_dim=512,
        embed_dim=128,
    ):
        super().__init__()

        self.encoder = CNNEncoder(
            out_channels=encoder_dim
        )

        self.pos_enc = PositionalEncoding2D(
            encoder_dim
        )

        self.decoder = AttnDecoder(
            vocab_size,
            embed_dim,
            encoder_dim,
            decoder_dim,
        )

    def encode(self, images):
        feats = self.encoder(images)

        feats = self.pos_enc(feats)

        B, C, H, W = feats.shape

        feats = feats.view(
            B,
            C,
            H * W,
        ).permute(
            0,
            2,
            1,
        )

        return feats

    def forward(
        self,
        images,
        target_seq,
        teacher_forcing_ratio=1.0,
    ):
        encoder_feats = self.encode(
            images
        )

        return self.decoder(
            encoder_feats,
            target_seq,
            teacher_forcing_ratio,
        )

    @torch.no_grad()
    def predict(
        self,
        images,
        sos_idx,
        eos_idx,
        max_len=150,
    ):
        encoder_feats = self.encode(
            images
        )

        return self.decoder.greedy_decode(
            encoder_feats,
            sos_idx,
            eos_idx,
            max_len,
        )

