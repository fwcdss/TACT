#!/usr/bin/env python #
# -*- coding: utf-8 -*-
#
# Copyright (c) 2024 fwyy.com, Inc. All Rights Reserved
#
"""
# Power by YunXING 2025/10/31 8:47
# File: transformer_base_inr.py
# Description: inr基础模型
"""
import argparse

# 系统内置引用

# 第三方库引入
import torch
import torch.nn as nn
from torch.nn.utils.rnn import unpad_sequence

# 业务引入
from layers.embed import DataEmbedding
from layers.transformer_enc_dec import Encoder, EncoderLayer
from layers.self_attention_family import FullAttention, AttentionLayer, ProbAttention


class CausalTransformerInrBase(nn.Module):
    """
    Basic transformer model for inr prediction
    """
    def __init__(self, args):
        super(CausalTransformerInrBase, self).__init__()
        self.args = args
        model_params = args.model_params

        # FFN
        self.dense = nn.Sequential(nn.Linear(model_params.dense.input_size, model_params.dense.proj_size),
                                   nn.ReLU(),
                                   nn.Dropout(model_params.dense.dropout),
                                   )

        # Transformer
        self.embedding = DataEmbedding(model_params.transformer.input_size,
                                       model_params.transformer.d_model,
                                       model_params.embedding.dropout)

        self.transformer_encoder = Encoder(
            [
                EncoderLayer(
                    attention=AttentionLayer(attention=FullAttention(mask_flag=True,
                                                                      scale=None,
                                                                      attention_dropout=model_params.transformer.dropout,
                                                                      output_attention=model_params.transformer.output_attention,
                                                                      lookback=model_params.transformer.lookback,
                                                                      ),
                                              d_model=model_params.transformer.d_model,
                                              n_heads=model_params.transformer.nhead
                                              ),
                    d_model=model_params.transformer.d_model,
                    d_ff=model_params.transformer.dim_feedforward,
                    dropout=model_params.transformer.dropout,
                ) for _ in range(model_params.transformer.num_layers)
            ],
            norm_layer=torch.nn.LayerNorm(model_params.transformer.d_model)
        )

        # Output projection
        self.output_layer = nn.Linear(model_params.dense.proj_size + model_params.transformer.d_model,
                                      model_params.output_size)

        self.criterion = nn.L1Loss()

    def forward(self, inputs_rnn, inputs_dense, lengths, labels=None):
        # Transformer
        x = self.embedding(inputs_rnn)
        output_transformer, _ = self.transformer_encoder(x=x)

        # Dense
        output_dense = self.dense(inputs_dense)
        broad_output_dense = output_dense.unsqueeze(1).repeat(1, output_transformer.size(1), 1)

        # Concat
        x_cat = torch.cat((output_transformer, broad_output_dense), dim=-1)

        # Projection
        output = self.output_layer(x_cat)

        # ACTIVE: fixed old method — two fixes applied
        #   FIX 1: output[:, :labels.size(1), :] — clip to labels' seq_len before unpad_sequence
        #          prevents garbage columns (extra padding) from leaking into logits
        #   FIX 2: logits.squeeze(-1) — (N,1) → (N,) so L1Loss gets matching (N,) vs (N,)
        #          (avoids PyTorch broadcast warning and wrong loss semantics)
        lengths_list = [lengths] if not isinstance(lengths, (list, tuple)) else list(lengths)

        if labels is not None:
            # FIX 1: clip output to labels' seq_len to exclude garbage columns
            output_clipped = output[:, :labels.size(1), :]

            unpad_output_inr = unpad_sequence(output_clipped, lengths_list, batch_first=True)
            logits = torch.cat(unpad_output_inr).squeeze(-1)      # FIX 2: (N,1) → (N,)

            unpad_labels = unpad_sequence(labels, lengths_list, batch_first=True)
            labels_flat = torch.cat(unpad_labels)

            loss = self.criterion(logits, labels_flat)

            return {
                'logits': logits,
                'logits_proj': output_clipped,
                'last_hiddens': x_cat,
                'length': lengths,
                'labels': labels_flat,
                'loss': loss,
            }
        else:
            # prediction path — no label, no loss
            unpad_output_inr = unpad_sequence(output, lengths_list, batch_first=True)
            logits = torch.cat(unpad_output_inr).squeeze(-1)

            return {
                'logits': logits,
                'logits_proj': output,
                'last_hiddens': x_cat,
                'length': lengths,
                'labels': None,
                'loss': None,
            }

        # COMMENTED: original old method (BROKEN — two bugs)
        #   BUG 1: unpad_sequence(output, ...) splits on full output.shape —
        #          if output has extra columns (padding from concat), they leak into logits
        #   BUG 2: criterion(logits.view(-1, 1), labels_flat) passes (N,1) vs (N,) →
        #          PyTorch broadcasts labels_flat to (N,1), changing loss semantics
        # # Ensure lengths is always a list (single-sample batch gives int, not list)
        # lengths_list = [lengths] if not isinstance(lengths, (list, tuple)) else list(lengths)
        #
        # unpad_output_inr = unpad_sequence(output, lengths_list, batch_first=True)
        # logits = torch.cat(unpad_output_inr)
        #
        # if labels is not None:
        #     unpad_labels = unpad_sequence(labels, lengths_list, batch_first=True)
        #     labels_flat = torch.cat(unpad_labels)
        #
        #     loss = self.criterion(logits.view(-1, self.args.model_params.output_size), labels_flat)
        #
        #     return {
        #         'logits': logits,
        #         'logits_proj': output,
        #         'last_hiddens': x_cat,
        #         'length': lengths,
        #         'labels': labels_flat,
        #         'loss': loss,
        #     }
        # else:
        #     return {
        #         'logits': logits,
        #         'logits_proj': output,
        #         'last_hiddens': x_cat,
        #         'length': lengths,
        #         'labels': None,
        #         'loss': None,
        #     }

        # COMMENTED: new mask-based method (same as concat_inr_mlp_transformer.py)
        #   This is clean and correct — kept as reference.
        # if labels is not None:
        #     batch_size, max_len = labels.shape
        #     device = inputs_rnn.device
        #     mask = torch.zeros(batch_size, max_len, dtype=torch.bool, device=device)
        #     lengths_list = [lengths] if not isinstance(lengths, (list, tuple)) else list(lengths)
        #     for i, length in enumerate(lengths_list):
        #         mask[i, :length] = True
        #
        #     logits_flat = output.squeeze(-1)[mask]
        #     labels_flat = labels[mask]
        #
        #     loss = self.criterion(logits_flat, labels_flat)
        #
        #     # Unpad logits for trainer compatibility
        #     logits_unpad = []
        #     for i, length in enumerate(lengths_list):
        #         logits_unpad.append(output[i, :length])
        #     logits_unpad = torch.cat(logits_unpad, dim=0)
        #
        #     return {
        #         'logits': logits_unpad,
        #         'logits_proj': output,
        #         'last_hiddens': x_cat,
        #         'length': lengths,
        #         'labels': labels_flat,
        #         'loss': loss,
        #     }
        # else:
        #     lengths_list = [lengths] if not isinstance(lengths, (list, tuple)) else list(lengths)
        #     logits_unpad = []
        #     for i, length in enumerate(lengths_list):
        #         logits_unpad.append(output[i, :length])
        #     logits_unpad = torch.cat(logits_unpad, dim=0)
        #
        #     return {
        #         'logits': logits_unpad,
        #         'logits_proj': output,
        #         'last_hiddens': x_cat,
        #         'length': lengths,
        #         'labels': None,
        #         'loss': None,
        #     }
