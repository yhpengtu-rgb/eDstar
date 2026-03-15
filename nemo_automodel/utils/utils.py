from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
import transformers

def unsqueeze_to_match(source: torch.Tensor, target: torch.Tensor, how: str = "suffix") -> torch.Tensor:
    return source

def expand_tensor_like(input_tensor: torch.Tensor, expand_to: torch.Tensor):
    assert input_tensor.ndim == 1, "Input tensor must be a 1d vector."
    assert (
        input_tensor.shape[0] == expand_to.shape[0]
    ), f"The first (batch_size) dimension must match. Got shape {input_tensor.shape} and {expand_to.shape}."

    dim_diff = expand_to.ndim - input_tensor.ndim

    t_expanded = input_tensor.clone()
    t_expanded = t_expanded.reshape(-1, *([1] * dim_diff))

    return t_expanded.expand_as(expand_to)

# @dataclass
# class QwenSFTCollator():
#     def __init__(
#         self,
#         tokenizer,
#         max_length: int = 8192,
#         response_cutoff_ratio: float = 0.01,
#     ):
#         self.tokenizer = tokenizer
#         self.max_length = max_length
#         self.response_cutoff_ratio = response_cutoff_ratio # Probability of post-collation truncation
#         self.tokenizer.pad_token_id = 151645 # <|im_end|>: 151645, <|endoftext|>: 151643
#         self.pad_id = self.tokenizer.pad_token_id

#     # -------------------------------------------------------------------------
#     # 3) Main call: pick truncation mode
#     # -------------------------------------------------------------------------
#     def __call__(self, input, return_tensors=None):
#         # tokenize
#         prompts = [_["prompt"] for _ in input]
#         responses = [_["response"] for _ in input]
#         prompt_ids = self.tokenizer(
#             prompts,
#             padding=True,
#             return_tensors="pt",
#             padding_side="left",
#         )["input_ids"]
#         response_ids = self.tokenizer(
#             responses,
#             padding=True,
#             return_tensors="pt",
#             padding_side="right"
#         )["input_ids"]

#         """
#         Randomly pick a response length from batch (`kept_len`) and trim other responses.
#         Before:
#         [<--promptA----><------responseA------>]
#         [<--promptB-><---responseB--->]
#         [<---promptC----><--respC-->]
#         After:
#         [<--promptA----><---respA--->]
#         [<--promptB-><--respB-->]
#         [<---promptC----><--respC-->]
#         kept_len = 10 -> trim each response to ≤10 tokens
#         """
#         assert prompt_ids.shape[1] < self.max_length, f"{prompt_ids.shape[1]}, {self.max_length}"
#         if prompt_ids.shape[1] + response_ids.shape[1] > self.max_length:
#             response_ids = response_ids[:, :self.max_length - prompt_ids.shape[1]]
#         elif self.response_cutoff_ratio > 0 and np.random.rand() < self.response_cutoff_ratio:
#             response_lens = torch.sum(response_ids != self.pad_id, dim=1) # [B,]
#             kept_len = int(np.random.choice(response_lens))
#             response_ids = response_ids[:, :kept_len]

#         input_ids = torch.cat([prompt_ids, response_ids], dim=1)
#         response_ids = torch.cat([-100 * torch.ones_like(prompt_ids), response_ids], dim=-1)

#         # create position_ids
#         idx = torch.arange(input_ids.shape[-1]).unsqueeze(0).expand(input_ids.shape[0], -1)
#         valid = ~((idx <= prompt_ids.shape[-1]) & (input_ids == self.pad_id)) # valid prompt + response tokens.
#         """
#         [[-1, -1, -1, 0, 1, 2, ..., 1035, 1036, 1037], [-1, -1,  0, 1, 2, 3, ..., 1049, 1050, 1051]]
#         """
#         position_ids = valid.long().cumsum(dim=1) - 1
#         """
#         [[1, 1, 1, 0, 1, 2, ..., 1035, 1036, 1037], [1, 1, 0, 1, 2, 3, ..., 1049, 1050, 1051],]
#         """
#         position_ids = position_ids.masked_fill(~valid, 1)

#         outputs = {
#             "input_ids": input_ids,
#             "labels": response_ids,
#             "position_ids": position_ids,
#             "start_pos": prompt_ids.shape[-1],
#         }

#         return outputs


# @dataclass
# class QwenSFTCollator():
#     def __init__(
#         self,
#         tokenizer,
#         max_length: int = 8192,
#         response_cutoff_ratio: float = 0.01,
#     ):
#         self.tokenizer = tokenizer
#         self.max_length = max_length
#         self.response_cutoff_ratio = response_cutoff_ratio # Probability of post-collation truncation
#         self.tokenizer.pad_token_id = 151645 # <|im_end|>: 151645, <|endoftext|>: 151643
#         self.pad_id = self.tokenizer.pad_token_id

#     # -------------------------------------------------------------------------
#     # 3) Main call: pick truncation mode
#     # -------------------------------------------------------------------------
#     def __call__(self, input, return_tensors=None):
#         # tokenize
#         prompt_ids_list = [torch.tensor(_["input_ids"], dtype=torch.long) for _ in input]
#         response_ids_list = [torch.tensor(_["labels"], dtype=torch.long) for _ in input]

#         # 1. 获取当前 batch 中最大的序列长度
#         max_len = max([p.size(0) for p in prompt_ids_list])
#         # 2. 创建一个形状为 (batch_size, max_len) 的 Tensor，并用pad_id初始化
#         prompt_ids = torch.full((len(prompt_ids_list), max_len), self.pad_id, dtype=torch.long)
#         # 3. 将数据填入Tensor的末尾, 实现左侧 Padding
#         for i, p in enumerate(prompt_ids_list):
#             prompt_ids[i, -p.size(0):] = p

#         # 处理 response, 直接使用 pad_sequence，默认为右侧填充
#         response_ids = pad_sequence(response_ids_list, batch_first=True, padding_value=self.pad_id)

#         assert input_ids.shape[1] < self.max_length, f"{input_ids.shape[1]}, {self.max_length}"
#         if input_ids.shape[1] + response_ids.shape[1] > self.max_length:
#             response_ids = response_ids[:, :self.max_length - input_ids.shape[1]]
#         elif self.response_cutoff_ratio > 0 and np.random.rand() < self.response_cutoff_ratio:
#             response_lens = torch.sum(response_ids != self.pad_id, dim=1) # [B,]
#             kept_len = int(np.random.choice(response_lens))
#             response_ids = response_ids[:, :kept_len]

#         input_ids = torch.cat([prompt_ids_list, response_ids], dim=1)
#         response_ids = torch.cat([-100 * torch.ones_like(prompt_ids), response_ids], dim=-1)

#         # create position_ids
#         idx = torch.arange(input_ids.shape[-1]).unsqueeze(0).expand(input_ids.shape[0], -1)
#         valid = ~((idx <= prompt_ids.shape[-1]) & (input_ids == self.pad_id)) # valid prompt + response tokens.
#         """
#         [[-1, -1, -1, 0, 1, 2, ..., 1035, 1036, 1037], [-1, -1,  0, 1, 2, 3, ..., 1049, 1050, 1051]]
#         """
#         position_ids = valid.long().cumsum(dim=1) - 1
#         """
#         [[1, 1, 1, 0, 1, 2, ..., 1035, 1036, 1037], [1, 1, 0, 1, 2, 3, ..., 1049, 1050, 1051],]
#         """
#         position_ids = position_ids.masked_fill(~valid, 1)

#         outputs = {
#             "input_ids": input_ids,
#             "labels": response_ids,
#             "position_ids": position_ids,
#             "start_pos": prompt_ids.shape[-1],
#         }

#         return outputs


@dataclass
class QwenSFTCollator():
    def __init__(
        self,
        tokenizer,
        max_length: int = 8192,
        response_cutoff_ratio: float = 0.01,
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.response_cutoff_ratio = response_cutoff_ratio # Probability of post-collation truncation
        self.tokenizer.pad_token_id = 151645 # <|im_end|>: 151645, <|endoftext|>: 151643
        self.pad_id = self.tokenizer.pad_token_id

    def __call__(self, input, return_tensors=None):
        max_prompt_len = max([len(_["input_ids"]) for _ in input])
        assert max_prompt_len < self.max_length - 1, f"prompt length: {max_prompt_len}, max length: {self.max_length}"

        # combine prompt and response
        prompt_ids_list = [torch.tensor(_["input_ids"], dtype=torch.long) for _ in input]
        response_ids_list = [torch.tensor(_["labels"], dtype=torch.long) for _ in input]

        start_pos = torch.tensor([_.shape[0] for _ in prompt_ids_list])
        input_ids_list = [torch.cat([prompt_ids_, response_ids_], dim=-1) for prompt_ids_, response_ids_ in zip(prompt_ids_list, response_ids_list)]
        input_ids = pad_sequence(input_ids_list, batch_first=True, padding_value=self.pad_id)

        labels_list = []
        for idx_ in range(input_ids.shape[0]):
            labels_ = input_ids[idx_].clone()
            labels_[:start_pos[idx_]] = -100
            labels_list.append(labels_)
        labels = torch.stack(labels_list, dim=0)

        # crop into max length
        if input_ids.shape[-1] > self.max_length:
            input_ids = input_ids[:, :self.max_length]
            labels = labels[:, :self.max_length]

        # create position_ids
        position_ids = torch.arange(input_ids.shape[1]).repeat(input_ids.shape[0], 1)

        outputs = {
            "input_ids": input_ids,
            "labels": labels,
            "position_ids": position_ids,
            "start_pos": start_pos,
        }

        return outputs


@dataclass
# class QwenPTCollator(transformers.DataCollatorForSeq2Seq):
class QwenPTCollator():
    def __init__(
        self,
        random_length_ratio: float = 0.01,
        ):
        super().__init__()
        self.random_length_ratio = random_length_ratio

    def __call__(self, features, return_tensors=None):
        # outputs = super().__call__(features, return_tensors=return_tensors)
        # input_ids, labels, attention_mask = (
        #     outputs["input_ids"],
        #     outputs["labels"],
        #     outputs.get("attention_mask", None),
        # )
        input_ids = torch.from_numpy(np.array([_["input_ids"] for _ in features]))
        # labels = torch.from_numpy(np.array([_["labels"] for _ in features]))
        labels = input_ids.clone()
        position_ids = torch.from_numpy(np.array([_["position_ids"] for _ in features]))

        attention_mask = None
        if "attention_mask" in features[0]:
            attention_mask = torch.from_numpy(np.array([_["attention_mask"] for _ in features]))

        bsz, seq_len = input_ids.shape
        # --- Random truncation for robustness ---
        if torch.rand(1).item() < self.random_length_ratio:
            random_len = torch.randint(2, seq_len + 1, (1,)).item()
            input_ids = input_ids[:, :random_len]
            labels = labels[:, :random_len]
            position_ids = position_ids[:, :random_len]
            if attention_mask is not None:
                attention_mask = attention_mask[:, :random_len]

        outputs = {
            "input_ids": input_ids,
            "labels": labels,
            "position_ids": position_ids,
            "start_pos": 0, # PT or CPT no prompt part.
        }
        if attention_mask is not None:
            outputs["attention_mask"] = attention_mask

        return outputs