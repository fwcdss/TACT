#!/usr/bin/env python #
# -*- coding: utf-8 -*-
#
# Copyright (c) 2024 fwyy.com, Inc. All Rights Reserved
#
"""
# Power by YunXING 2024/4/30 8:47
# File: transformer_base.py
# Description: 基础模型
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


class CausalTransformerBase(nn.Module):
    """
    Basic transformer model
    """
    def __init__(self, args):
        super(CausalTransformerBase, self).__init__()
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

        self.criterion = nn.CrossEntropyLoss()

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

        unpad_output_inr = unpad_sequence(output, lengths, batch_first=True)
        logits = torch.cat(unpad_output_inr)

        if labels is not None:
            unpad_labels = unpad_sequence(labels, lengths, batch_first=True)
            labels_flat = torch.cat(unpad_labels)

            loss = self.criterion(logits.view(-1, self.args.model_params.output_size),
                                  labels_flat)

            return {
                'logits': logits,
                'logits_proj': output,
                'last_hiddens': x_cat,
                'length': lengths,
                'labels': labels_flat,
                'loss': loss,
            }
        else:
            return {
                'logits': logits,
                'logits_proj': output,
                'last_hiddens': x_cat,
                'length': lengths,
                'labels': None,
                'loss': None,
            }
