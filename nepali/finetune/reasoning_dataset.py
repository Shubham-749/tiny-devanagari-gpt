"""Prompt-masked Q&A dataset for reasoning finetuning (Model L / Nepali).

Unlike train/dataset.py's TokenWindowDataset (random windows over a continuous
pretraining token stream), this is a finite, indexed dataset over discrete
prompt->answer examples from scripts/reasoning_gen_lib.py's generated JSONL.
Each example is packed as <bos> prompt_tokens answer_tokens <eos>, and the
loss target masks out every position up to and including the prompt so the
model is only trained to predict the answer (plus its terminating <eos>),
not to reproduce the fact/question text it was given.
"""

import json

import sentencepiece as spm
import torch
from torch.utils.data import Dataset

IGNORE_INDEX = -100  # matches GPTLanguageModel.forward's default ignore_index


class ReasoningDataset(Dataset):
    def __init__(self, jsonl_path: str, sp_model_path: str, max_len: int = 48):
        """max_len=48 comfortably covers this dataset (observed max ~36 tokens
        for <bos>+prompt+answer+<eos>) while staying far under the model's
        context_length=256."""
        self.sp = spm.SentencePieceProcessor(model_file=sp_model_path)
        self.max_len = max_len
        self.bos_id, self.eos_id, self.pad_id = self.sp.bos_id(), self.sp.eos_id(), self.sp.pad_id()

        self.examples = []
        with open(jsonl_path, encoding="utf-8") as f:
            for line in f:
                self.examples.append(json.loads(line))

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        record = self.examples[idx]
        prompt_ids = self.sp.encode(record["prompt"])
        answer_ids = self.sp.encode(record["answer"])
        full = [self.bos_id] + prompt_ids + answer_ids + [self.eos_id]
        if len(full) > self.max_len:
            raise ValueError(
                f"example {idx} needs {len(full)} tokens, exceeds max_len={self.max_len} "
                "-- raise max_len or check for an unusually long generated example"
            )

        # bos + prompt tokens: everything the model is *given*, not asked to produce.
        prompt_len = 1 + len(prompt_ids)

        input_ids = full[:-1]
        target_ids = full[1:]
        # target_ids[i] predicts full[i+1]; mask every i where that prediction
        # still falls inside the prompt (i.e. i+1 < prompt_len).
        target_ids = [
            tok if (i + 1) >= prompt_len else IGNORE_INDEX for i, tok in enumerate(target_ids)
        ]

        pad_amount = (self.max_len - 1) - len(input_ids)
        input_ids = input_ids + [self.pad_id] * pad_amount
        target_ids = target_ids + [IGNORE_INDEX] * pad_amount

        return torch.tensor(input_ids, dtype=torch.long), torch.tensor(target_ids, dtype=torch.long)
