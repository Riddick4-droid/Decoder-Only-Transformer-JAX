# tokenizer.py
from typing import List, Union
from transformers import AutoTokenizer
import tiktoken

class SimpleTokenizer:
    """Character-level tokenizer for demos."""
    def __init__(self, text: str = None):
        if text is not None:
            chars = sorted(list(set(text)))
            self.stoi = {ch: i for i, ch in enumerate(chars)}
            self.itos = {i: ch for i, ch in enumerate(chars)}
            self.vocab_size = len(chars)
        else:
            # Placeholder
            self.stoi = {}
            self.itos = {}
            self.vocab_size = 0

    def encode(self, s: str) -> List[int]:
        return [self.stoi.get(ch, 0) for ch in s]

    def decode(self, ids: List[int]) -> str:
        return ''.join([self.itos.get(i, '?') for i in ids])

class HFTokenizer:
    """Wrapper for HuggingFace tokenizer."""
    def __init__(self, model_name: str = "gpt2"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.vocab_size = self.tokenizer.vocab_size

    def encode(self, s: str) -> List[int]:
        return self.tokenizer.encode(s, add_special_tokens=True)

    def decode(self, ids: List[int]) -> str:
        return self.tokenizer.decode(ids)
    
class TikToken_Tokenizer:
    def __init__(self,model_name='gpt2'):
        self.tokenizer = tiktoken.get_encoding(model_name)
        self.special_tokens = self.tokenizer.special_tokens_set
        self.vocab_size = self.tokenizer.n_vocab
    def encode(self,text:str ):
        """Convert text into token ids"""
        return self.tokenizer.encode(text)
    def decode(self,tokens:list):
        """Convert token ids back to text"""
        return self.tokenizer.decode(tokens)