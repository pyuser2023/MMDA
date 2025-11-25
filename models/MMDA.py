import torch
import torch.nn as nn
import torch.nn.functional as F
from layers.AdaFormer_Enc import Encoder, EncoderLayer
from layers.Text_Enc import TextEncoder, TextEncoderLayer
from layers.SelfAttention_Family import FullAttention, AttentionLayer, vocabAlign_Layer
from layers.Embed import DataEmbedding_inverted
import numpy as np
from transformers import GPT2Config, GPT2Model, GPT2Tokenizer
import geomloss

class Model(nn.Module):

    def __init__(self, configs):
        super(Model, self).__init__()
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        # Embedding
        self.enc_embedding = DataEmbedding_inverted(configs.seq_len, configs.d_model, configs.embed, configs.freq,
                                                    configs.dropout)

        # LLM
        self.gpt2_config = GPT2Config.from_pretrained('/root/autodl-tmp/gpt2Model')
        self.llm_model = GPT2Model.from_pretrained(
            '/root/autodl-tmp/gpt2Model',
            config=self.gpt2_config,
        )
        # self.word_embeddings = self.llm_model.get_input_embeddings().weight
        self.word_embeddings = torch.load('/root/autodl-tmp/llm_kmeans.pt', map_location='cuda')
        # self.vocab_size = self.word_embeddings.shape[0]
        # self.num_tokens = 512
        # self.reduction_layer = nn.Linear(self.vocab_size, self.num_tokens)

        # Encoder
        self.time_encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(False, configs.factor, attention_dropout=configs.dropout,
                                      output_attention=False), configs.d_model, configs.n_heads),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation
                ) for l in range(configs.e_layers)
            ],
            norm_layer=torch.nn.LayerNorm(configs.d_model)
        )
        
        self.llm_model.h = self.llm_model.h[:configs.e_layers-1]
        for i, (name, param) in enumerate(self.llm_model.named_parameters()):
            if 'wpe' in name or 'ln' in name:
                param.requires_grad = True
            else:
                param.requires_grad = False
        self.text_in_proj = nn.Linear(configs.d_model, configs.d_llm)
        self.text_out_proj = nn.Linear(configs.d_llm, configs.d_model)
                
        self.vocabAlign = vocabAlign_Layer(configs.d_model, configs.d_llm, configs.n_heads)
        # Decoder
        if self.task_name == 'long_term_forecast' or self.task_name == 'short_term_forecast':
            self.projection = nn.Linear(2*configs.d_model, configs.pred_len, bias=True)

        self.MMD = BatchMMDAlignment()
        self.MMD_time_proj = nn.Linear(configs.d_model, configs.d_model)
        self.MMD_text_proj = nn.Linear(configs.d_llm, configs.d_model)
        self.res_layer = nn.Linear(configs.d_model, 2*configs.d_model)

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        # Normalization from Non-stationary Transformer
        means = x_enc.mean(1, keepdim=True).detach()
        x_enc = x_enc - means
        stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x_enc /= stdev

        _, _, N = x_enc.shape

        # Embedding
        enc_out = self.enc_embedding(x_enc, x_mark_enc)
        x_res = self.res_layer(enc_out)
        # text_enc = self.reduction_layer(self.word_embeddings.permute(1, 0)).permute(1, 0)
        text_enc = self.word_embeddings
        text_align, vocab_attns = self.vocabAlign(enc_out, text_enc, text_enc)
        
        # text_out, text_layers, attns = self.text_encoder(text_align, attn_mask=None)
        text_align = self.text_in_proj(text_align)
        text_layers = self.llm_model(inputs_embeds=text_align, output_hidden_states=True)
        text_out = text_layers.last_hidden_state
        text_layers = text_layers.hidden_states
        
        enc_out, enc_layers, attns = self.time_encoder(enc_out, attn_mask=None)

        text_layers = torch.cat(text_layers, dim=0)
        enc_layers = torch.cat(enc_layers, dim=0)
        
        text_out_mmd = self.MMD_text_proj(text_layers)
        enc_out_mmd = self.MMD_time_proj(enc_layers)
        alignment_loss = self.MMD(text_out_mmd, enc_out_mmd)
        
        text_out = self.text_out_proj(text_out)
        alignment_loss = alignment_loss + self.MMD(text_out, enc_out)
        enc_out = torch.cat([text_out, enc_out], dim=-1)
        enc_out = enc_out + x_res

        dec_out = self.projection(enc_out).permute(0, 2, 1)[:, :, :N]
        # De-Normalization from Non-stationary Transformer
        dec_out = dec_out * (stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
        dec_out = dec_out + (means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
        return dec_out, alignment_loss

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        if self.task_name == 'long_term_forecast' or self.task_name == 'short_term_forecast':
            dec_out, alignment_loss = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
            return dec_out[:, -self.pred_len:, :], alignment_loss  # [B, L, D]
        return None

class BatchMMDAlignment(nn.Module):
    def __init__(self):
        super(BatchMMDAlignment, self).__init__()

    def batch_mmd_loss(self, source, target):
        batch_size, n_nodes, feat_dim = source.shape
        
        # 重塑为 [B*N, D]
        source_flat = source.reshape(-1, feat_dim)
        target_flat = target.reshape(-1, feat_dim)
        
        # 计算高斯核
        X = torch.cat([source_flat, target_flat], dim=0)
        XX = torch.mm(X, X.t())
        X_sqnorms = torch.diag(XX)
        X_dist_sq = X_sqnorms.unsqueeze(1) + X_sqnorms.unsqueeze(0) - 2 * XX
        
        # 使用中位数作为带宽
        median_dist = torch.median(X_dist_sq[X_dist_sq > 0])
        bandwidth = torch.sqrt(median_dist / 2)
        
        K = torch.exp(-X_dist_sq / (bandwidth ** 2 + 1e-8))
        
        # 计算MMD
        K_XX = K[:batch_size*n_nodes, :batch_size*n_nodes]
        K_YY = K[batch_size*n_nodes:, batch_size*n_nodes:]
        K_XY = K[:batch_size*n_nodes, batch_size*n_nodes:]
        
        mmd = (K_XX.mean() + K_YY.mean() - 2 * K_XY.mean())
        return mmd

    def forward(self, text_modality, time_modality):
        
        mmd_loss = self.batch_mmd_loss(text_modality, time_modality)
        return mmd_loss