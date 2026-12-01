"""Byte-level BPE tokenizer (GPT-4-style split regex, NFC normalisation for Korean)."""
from tokenizers import Tokenizer, Regex, decoders, models, normalizers, pre_tokenizers, trainers

# Chat special tokens are reserved now so the SFT stage needs no vocab resize.
SPECIAL_TOKENS = [
    "<|bos|>",
    "<|pad|>",
    "<|system_start|>", "<|system_end|>",
    "<|user_start|>", "<|user_end|>",
    "<|assistant_start|>", "<|assistant_end|>",
    "<|tool_start|>", "<|tool_end|>",
]

# GPT-4 style split, but every digit is its own token (as in LLaMA/DeepSeek): place values stay
# aligned ("1234" -> 1|2|3|4), which makes multi-digit arithmetic much easier to learn.
SPLIT_PATTERN = (
    r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""
)


def new_tokenizer() -> Tokenizer:
    tok = Tokenizer(models.BPE())
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(SPLIT_PATTERN), behavior="isolated", invert=False),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel()
    return tok


def train_tokenizer(text_iter, vocab_size=32768, length=None) -> Tokenizer:
    tok = new_tokenizer()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        min_frequency=2,
        show_progress=True,
    )
    tok.train_from_iterator(text_iter, trainer=trainer, length=length)
    return tok


def load_tokenizer(path="tokenizer/tokenizer.json") -> Tokenizer:
    return Tokenizer.from_file(path)


class StreamDecoder:
    """Turn a stream of token ids into text pieces. A Korean character is 3 bytes and can be split
    across byte-level tokens, so text is held back until the character is complete."""

    def __init__(self, tok: Tokenizer, prefix_ids=()):
        self.tok, self.ids = tok, list(prefix_ids)
        self.text = tok.decode(self.ids)

    def push(self, token_id: int) -> str:
        self.ids.append(token_id)
        text = self.tok.decode(self.ids)
        if text.endswith("�"):  # incomplete multi-byte character
            return ""
        new, self.text = text[len(self.text):], text
        return new
