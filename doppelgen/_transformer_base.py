import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset


class FDIBinner:
    """
    Freedman–Diaconis binner for continuous columns.
    Determines bin edges using the Freedman–Diaconis rule:
        bin_width = 2 * IQR / n^(1/3).
    Creates equally spaced bins from min to max.
    """

    def __init__(self, min_bins=2, max_bins=100):
        self.min_bins = min_bins
        self.max_bins = max_bins
        self.edges = None

    def fit(self, series: pd.Series) -> np.ndarray:
        """
        Compute Freedman–Diaconis bin edges for the given series.
        Returns the bin edges (length = #bins + 1).
        """
        data = series.dropna().values
        if len(data) < 2:
            # trivial fallback
            self.edges = np.array([0.0, 1.0])
            return self.edges

        data_min, data_max = data.min(), data.max()
        if data_min == data_max:
            # entire column is one value
            self.edges = np.array([data_min, data_min + 1e-6])
            return self.edges

        # Freedman–Diaconis rule
        q1, q3 = np.percentile(data, [25, 75])
        iqr = q3 - q1
        bin_width = 2.0 * iqr / (len(data) ** (1 / 3.0))
        if bin_width <= 0:
            bin_width = (data_max - data_min) / 10.0  # fallback

        # figure out the number of bins, clamp to [min_bins, max_bins]
        raw_bins = int(np.ceil((data_max - data_min) / bin_width))
        nbins = max(self.min_bins, min(raw_bins, self.max_bins))

        # define edges as nbins equally spaced intervals
        self.edges = np.linspace(data_min, data_max, nbins + 1)
        return self.edges

    def digitize(self, x: float) -> int:
        """
        Return the bin index for value x, clamping to [0, len(edges)-2].
        """
        idx = np.searchsorted(self.edges, x, side="right") - 1
        idx = max(0, min(idx, len(self.edges) - 2))
        return idx

    def sample_from_bin(
        self, bin_idx: int, rng: np.random.Generator | None = None
    ) -> float:
        """
        Uniformly sample in bin range [edges[bin_idx], edges[bin_idx+1]).
        """
        if rng is None:
            rng = np.random.default_rng()
        left = self.edges[bin_idx]
        right = self.edges[bin_idx + 1]
        if left == right:
            return left
        return float(rng.uniform(left, right))


# ------------------------------------------------------------
# BinnedTabularDataset
# ------------------------------------------------------------
class BinnedTabularDataset(Dataset):
    """
    Stores all columns as integer-coded tokens. For continuous columns,
    these are bin indices. For originally categorical columns,
    they are label-encoded categories.
    """

    def __init__(
        self, df: pd.DataFrame, data_type_info: dict, binner_dict: dict[str, np.ndarray]
    ):
        """
        df: DataFrame where every column is an integer code.
            - continuous => bin index
            - categorical => category code
        binner_dict: (col -> edges array) or similar usage (not strictly needed here).
        """
        super().__init__()
        self.df = df.reset_index(drop=True)
        self.cols = df.columns.tolist()
        self.data_type_info = data_type_info
        self.binner_dict = binner_dict  # might not be necessary beyond debug/tracking

        # All columns are effectively "categorical tokens" now
        self.cat_cols = self.cols
        self.cat_array = self.df[self.cat_cols].values.astype(
            np.int64
        )  # shape (N, n_cols)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        # Return just cat_vals
        cat_vals = self.cat_array[idx]
        return cat_vals


# ------------------------------------------------------------
# Masked collator for discrete tokens
# ------------------------------------------------------------
def binned_masked_collator(batch, mask_prob=0.15, mask_token=-100, generator=None):
    """
    Collator for BERT-style training:
      - 'batch' is a list of cat_vals (int-coded), each shape (n_cols,)
      - stack them => (bs, n_cols)
      - randomly mask some fraction => cat_in
      - cat_target is the original unmasked
    """
    cat_list = batch  # each item is np array shape (n_cols,)
    cat_tensor = torch.as_tensor(np.array(cat_list), dtype=torch.long)
    cat_target = cat_tensor.clone()

    # Probability mask
    mask_mat = torch.rand(cat_tensor.shape, generator=generator) < mask_prob
    cat_tensor[mask_mat] = mask_token

    return cat_tensor, cat_target, mask_mat


# ------------------------------------------------------------
# BinnedTabTransformer
# ------------------------------------------------------------
class BinnedTabTransformer(nn.Module):
    """
    Expects columns as discrete tokens with possibly different vocab sizes.
    """

    def __init__(
        self,
        vocab_sizes: list[int],
        d_model=128,
        nhead=4,
        num_layers=4,
        dropout=0.1,
        mask_token=-100,
    ):
        super().__init__()
        self.n_cols = len(vocab_sizes)
        self.vocab_sizes = vocab_sizes
        self.d_model = d_model
        self.mask_token = mask_token

        # Embedding for each column
        self.embeddings = nn.ModuleList(
            [nn.Embedding(vs, d_model) for vs in vocab_sizes]
        )
        # Special mask embedding for each column
        self.mask_embeddings = nn.ParameterList(
            [nn.Parameter(torch.randn(d_model)) for _ in vocab_sizes]
        )

        self.pos_emb = nn.Embedding(self.n_cols, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dropout=dropout, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.dropout = nn.Dropout(dropout)

        # Output heads: one linear => vocab_size for each column
        self.output_heads = nn.ModuleList(
            [nn.Linear(d_model, vs) for vs in vocab_sizes]
        )

    def forward(self, cat_in):
        """
        cat_in: (bs, n_cols) with masked positions = self.mask_token
        Return: list of length n_cols, each => (bs, vocab_size)
        """
        bs = cat_in.size(0)

        emb_list = []
        for i in range(self.n_cols):
            col_vals = cat_in[:, i]  # (bs,)
            mask_idx = col_vals == self.mask_token
            emb = self.embeddings[i](col_vals.clamp(min=0))  # clamp negatives to 0
            emb[mask_idx] = self.mask_embeddings[i]
            emb_list.append(emb)  # shape => (bs, d_model)

        # Stack => (bs, n_cols, d_model)
        seq = torch.stack(emb_list, dim=1)

        # Positional embeddings
        positions = torch.arange(0, self.n_cols, device=seq.device).unsqueeze(
            0
        )  # (1, n_cols)
        pos_emb = self.pos_emb(positions).expand(bs, -1, -1)  # (bs, n_cols, d_model)
        seq = seq + pos_emb
        seq = self.dropout(seq)

        out = self.transformer(seq)  # => (bs, n_cols, d_model)

        logits_list = []
        for i in range(self.n_cols):
            token_out = out[:, i, :]  # (bs, d_model)
            logits_i = self.output_heads[i](token_out)  # => (bs, vocab_size_i)
            logits_list.append(logits_i)
        return logits_list
