"""Tiny sentence-transformers models, saved to a folder for the Hugging Face adapters' tests.

Their weights are random from a fixed seed, so they mean nothing but are the same on
every run: enough to load a model and check what comes back, with no download.
"""

from pathlib import Path

import torch
from sentence_transformers import SentenceTransformer, SparseEncoder
from sentence_transformers.base.modules import Transformer
from sentence_transformers.sentence_transformer.modules import Pooling
from sentence_transformers.sparse_encoder.modules import SpladePooling
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import (
    BertConfig,
    BertForMaskedLM,
    BertForSequenceClassification,
    PreTrainedTokenizerFast,
)

# The vocabulary of the masked language model under the dense and SPLADE models
WORDS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "annual", "leave", "days"]

# Prepended to the SPLADE model's queries only, so a query's weights differ from a
# passage's
QUERY_PROMPT = "days "

# How many tokens the tiny cross-encoder can read
CROSS_ENCODER_LIMIT = 64


def build_splade(folder: Path, *, silent: bool = False) -> None:
    """Save a tiny SPLADE model (masked LM + max pooling) with a query prompt.

    `silent` gives every token a large negative logit, so SPLADE weighs nothing.
    """
    checkpoint = folder.parent / f"{folder.name}-checkpoint"
    build_masked_language_model(checkpoint, silent=silent)
    SparseEncoder(
        modules=[
            Transformer(str(checkpoint), transformer_task="fill-mask"),
            SpladePooling(pooling_strategy="max"),
        ],
        device="cpu",
        prompts={"query": QUERY_PROMPT},
    ).save(str(folder))


def build_dense(folder: Path) -> None:
    """Save a tiny dense sentence-transformers model (BERT + mean pooling)."""
    checkpoint = folder.parent / f"{folder.name}-checkpoint"
    build_masked_language_model(checkpoint)
    SentenceTransformer(
        modules=[Transformer(str(checkpoint)), Pooling(8)], device="cpu"
    ).save(str(folder))


def build_masked_language_model(folder: Path, *, silent: bool = False) -> None:
    """Save a tiny BERT masked language model and its tokenizer, as transformers does."""
    tokenizer = Tokenizer(
        models.WordLevel({w: i for i, w in enumerate(WORDS)}, unk_token="[UNK]")
    )
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    # transformers leaves these constructors untyped.
    PreTrainedTokenizerFast(  # type: ignore[no-untyped-call]
        tokenizer_object=tokenizer,
        unk_token="[UNK]",
        pad_token="[PAD]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        mask_token="[MASK]",
        model_max_length=32,
    ).save_pretrained(folder)
    config = BertConfig(
        vocab_size=len(WORDS),
        hidden_size=8,
        num_hidden_layers=1,
        num_attention_heads=1,
        intermediate_size=16,
        max_position_embeddings=32,
    )
    # A fixed seed, so every run builds the same model; forked, so the seed doesn't
    # leak into other tests
    with torch.random.fork_rng():
        torch.manual_seed(0)
        model = BertForMaskedLM(config)  # type: ignore[no-untyped-call]
    if silent:
        with torch.no_grad():
            model.cls.predictions.bias.fill_(-100.0)
    model.save_pretrained(folder)


def build_cross_encoder(folder: Path, *, labels: int) -> None:
    """Save a tiny BERT cross-encoder with random weights and `labels` outputs."""
    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "annual", "leave", "days", "interest"]
    tokenizer = Tokenizer(
        models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="[UNK]")
    )
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]",
        pair="[CLS] $A [SEP] $B [SEP]",
        special_tokens=[("[CLS]", 2), ("[SEP]", 3)],
    )
    # transformers leaves these constructors untyped.
    PreTrainedTokenizerFast(  # type: ignore[no-untyped-call]
        tokenizer_object=tokenizer,
        unk_token="[UNK]",
        pad_token="[PAD]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        model_max_length=CROSS_ENCODER_LIMIT,
    ).save_pretrained(folder)
    config = BertConfig(
        vocab_size=len(words),
        hidden_size=8,
        num_hidden_layers=1,
        num_attention_heads=1,
        intermediate_size=16,
        max_position_embeddings=CROSS_ENCODER_LIMIT,
        # BERT's default (0.02) leaves one token's effect on the score so small that
        # texts differing by a word tied in about 1 model in 5, and 1.0 ties too (in
        # about 1 in 12); from 0.2 to 0.5, none of 300 seeds tied
        initializer_range=0.3,
    )
    config.num_labels = labels
    # A fixed seed, so every run builds the same model; forked, so the seed doesn't
    # leak into other tests
    with torch.random.fork_rng():
        torch.manual_seed(0)
        model = BertForSequenceClassification(config)  # type: ignore[no-untyped-call]
    model.save_pretrained(folder)
