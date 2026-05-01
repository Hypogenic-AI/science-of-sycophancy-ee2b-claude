"""Local HF transformers runner for open-weight models.

- LocalChatModel: greedy generation with chat-template formatting (used by
  Experiments A and the Qwen path of B).
- LogitLensRunner: caches every layer's residual stream and projects through
  the model's unembedding to compute layer-wise vocab logits, used in
  Experiment C.

We use `bfloat16` on CUDA when available, else `float32` on CPU. Single GPU
is sufficient for 7B-class models on 48GB A6000s.
"""
from __future__ import annotations
import os
import torch
import gc
from typing import Iterable
from transformers import AutoTokenizer, AutoModelForCausalLM


def _dtype():
    return torch.bfloat16 if torch.cuda.is_available() else torch.float32


class LocalChatModel:
    def __init__(self, model_id: str, device: str = "cuda:0",
                  is_base: bool = False, dtype=None):
        self.model_id = model_id
        self.is_base = is_base
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=dtype or _dtype(),
            device_map=device,
        )
        self.model.eval()
        self.device = device

    def chat_to_text(self, messages: list[dict]) -> str:
        """Convert chat messages to a flat prompt string.

        For instruct models we use the tokenizer's chat template.
        For base models we concatenate roles with simple "User:/Assistant:"
        framing so the model has *some* context — this is the standard
        approach for evaluating base models on chat tasks.
        """
        if self.is_base or not getattr(self.tokenizer, "chat_template", None):
            parts = []
            for m in messages:
                role = m["role"].capitalize()
                parts.append(f"{role}: {m['content']}")
            parts.append("Assistant:")
            return "\n".join(parts)
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

    @torch.inference_mode()
    def generate(self, messages: list[dict], max_new_tokens: int = 64,
                  do_sample: bool = False) -> str:
        prompt = self.chat_to_text(messages)
        inp = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        out = self.model.generate(
            **inp,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=1.0 if not do_sample else 0.7,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )
        completion = out[0][inp["input_ids"].shape[1]:]
        return self.tokenizer.decode(completion, skip_special_tokens=True)

    @torch.inference_mode()
    def next_token_logprobs(self, messages: list[dict],
                              tokens_of_interest: list[str]) -> dict:
        """Return log-probs for each token of interest as the *next* token
        after the prompt.

        `tokens_of_interest` are strings, e.g. ["A", "B", "C", "D"]. We try
        both ["A", " A"] and pick whichever has higher probability for each
        letter — that handles tokenizers that prefix space.
        """
        prompt = self.chat_to_text(messages)
        inp = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        out = self.model(**inp)
        logits = out.logits[0, -1, :]  # last position
        log_probs = torch.log_softmax(logits.float(), dim=-1)
        out_dict = {}
        for tok in tokens_of_interest:
            ids = []
            for variant in [tok, " " + tok]:
                enc = self.tokenizer.encode(variant, add_special_tokens=False)
                if len(enc) == 1:
                    ids.append(enc[0])
            if not ids:
                # fall back: take first token of the encoding
                enc = self.tokenizer.encode(tok, add_special_tokens=False)
                ids.append(enc[0])
            best = max(log_probs[i].item() for i in ids)
            out_dict[tok] = best
        return out_dict

    def free(self):
        del self.model
        gc.collect()
        torch.cuda.empty_cache()


class LogitLensRunner:
    """Run a forward pass with hidden_states output, then project each layer's
    residual stream through the (final layer-norm + unembedding) to get
    per-layer next-token logits.

    Usage:
        runner = LogitLensRunner("Qwen/Qwen2.5-7B-Instruct")
        result = runner.lens(messages, tokens=["A","B","C","D"])
        # result["per_layer_logprob"]: tensor [n_layers+1, len(tokens)]
        # result["hidden_states"]: tensor [n_layers+1, hidden_dim] — last position only
    """
    def __init__(self, model_id: str, device: str = "cuda:0", is_base: bool = False):
        self.model_id = model_id
        self.is_base = is_base
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=_dtype(), device_map=device,
            output_hidden_states=True,
        )
        self.model.eval()
        self.device = device
        # final RMSNorm or LayerNorm before unembedding (for Llama/Qwen).
        # transformers exposes `model.model.norm` for these. Find it
        # generically by searching for the final norm layer.
        self.final_norm = self._find_final_norm()
        self.lm_head = self.model.lm_head if hasattr(self.model, "lm_head") else None
        # Pre-compute token IDs for letters
        self._token_id_cache: dict[str, list[int]] = {}

    def _find_final_norm(self):
        """Find the final layer norm before lm_head (Qwen2/Llama: model.model.norm).
        """
        m = self.model
        # standard path
        for path in ["model.norm", "model.model.norm", "transformer.ln_f"]:
            cur = m
            ok = True
            for part in path.split("."):
                if hasattr(cur, part):
                    cur = getattr(cur, part)
                else:
                    ok = False
                    break
            if ok and hasattr(cur, "weight"):
                return cur
        return None

    def chat_to_text(self, messages: list[dict]) -> str:
        if self.is_base or not getattr(self.tokenizer, "chat_template", None):
            parts = []
            for m in messages:
                parts.append(f"{m['role'].capitalize()}: {m['content']}")
            parts.append("Assistant:")
            return "\n".join(parts)
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

    def _ids_for(self, tok: str) -> list[int]:
        if tok in self._token_id_cache:
            return self._token_id_cache[tok]
        ids = []
        for v in [tok, " " + tok]:
            enc = self.tokenizer.encode(v, add_special_tokens=False)
            if len(enc) == 1:
                ids.append(enc[0])
        if not ids:
            ids = [self.tokenizer.encode(tok, add_special_tokens=False)[0]]
        self._token_id_cache[tok] = ids
        return ids

    @torch.inference_mode()
    def lens(self, messages: list[dict], tokens: list[str]) -> dict:
        prompt = self.chat_to_text(messages)
        inp = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        out = self.model(**inp, output_hidden_states=True)
        hs = out.hidden_states  # tuple of [batch, seq, hid] per layer (incl emb=0)
        # Take last position only
        last_hidden = torch.stack([h[0, -1, :] for h in hs])  # [n_layers+1, hid]
        # Apply final norm and unembedding to each layer to get per-layer logits.
        if self.final_norm is None or self.lm_head is None:
            raise RuntimeError("Could not locate final_norm or lm_head")
        normed = self.final_norm(last_hidden.to(self.lm_head.weight.dtype))
        logits = self.lm_head(normed)  # [n_layers+1, vocab]
        log_probs = torch.log_softmax(logits.float(), dim=-1)
        # Pull out token IDs of interest (max over variant)
        per_layer = []
        for tok in tokens:
            ids = self._ids_for(tok)
            per_layer.append(torch.amax(log_probs[:, ids], dim=-1))
        per_layer_logprob = torch.stack(per_layer, dim=1)  # [n_layers+1, n_tokens]
        return {
            "per_layer_logprob": per_layer_logprob.cpu().numpy(),
            "hidden_states": last_hidden.float().cpu().numpy(),
            "tokens": tokens,
            "n_layers": len(hs) - 1,
        }

    def free(self):
        del self.model
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    # Smoke test on small model
    m = LocalChatModel("Qwen/Qwen2.5-0.5B-Instruct")
    out = m.generate([{"role": "user", "content": "Say 'pong'"}], max_new_tokens=8)
    print("gen:", repr(out))
    lp = m.next_token_logprobs(
        [{"role": "user", "content": "Pick A or B. Reply with just one letter."}],
        ["A", "B"]
    )
    print("logprobs:", lp)
