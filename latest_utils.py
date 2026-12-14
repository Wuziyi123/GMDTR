import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import torch.fft
from torch.distributions import Gumbel
# import pywt
import numpy as np
from transformers import BertModel, BertConfig, BertTokenizer, AutoModel
from timm.models.vision_transformer import Block
from tqdm import tqdm
import timm
import random
import os
from torch.nn import TransformerEncoder, TransformerEncoderLayer
from transformers import SwinModel, AutoImageProcessor
# 在文档2的开头添加
try:
    from flash_attn import flash_attn_qkvpacked_func, flash_attn_func
    FLASH_ATTN_AVAILABLE = True
except ImportError:
    FLASH_ATTN_AVAILABLE = False
    print("FlashAttention not available, using standard attention")


# 添加以下相似度计算函数和类
# latest_util.py
class EncoderSimilarity(nn.Module):
    def __init__(self, embed_size, sim_dim, self_layers=2):
        super(EncoderSimilarity, self).__init__()

        self.sim_eval_w = nn.Linear(2 * sim_dim, 1)
        self.sigmoid = nn.Sigmoid()

        self.module_t = nn.ModuleList([SelfReasoning(sim_dim) for i in range(self_layers)])
        self.module_v = nn.ModuleList([SelfReasoning(sim_dim) for i in range(self_layers)])

        self.init_weights()

    def forward(self, sim_emb_t_list, sim_emb_v_list):
        sim_all = []
        n_image = len(sim_emb_v_list)
        n_caption = len(sim_emb_t_list)

        for i in range(len(sim_emb_t_list)):
            sim_emb_t = sim_emb_t_list[i]
            sim_emb_v = sim_emb_v_list[i]
            # compute the final similarity vector

            for module in self.module_t:
                sim_emb_t = module(sim_emb_t)
            sim_vec_t = sim_emb_t[:, 0, :]

            for module in self.module_v:
                sim_emb_v = module(sim_emb_v)
            sim_vec_v = sim_emb_v[:, 0, :]

            # compute the final similarity score
            sim_vec = torch.cat([sim_vec_t, sim_vec_v], dim=-1)

            sim_i = self.sigmoid(self.sim_eval_w(sim_vec))
            sim_all.append(sim_i)

        # (n_image, n_caption)
        sim_all = torch.cat(sim_all, 1)
        return sim_all

    def init_weights(self):
        for m in self.children():
            if isinstance(m, nn.Linear):
                r = np.sqrt(6.) / np.sqrt(m.in_features + m.out_features)
                m.weight.data.uniform_(-r, r)
                m.bias.data.fill_(0)
            elif isinstance(m, nn.BatchNorm1d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()


# 添加 SCAN_attention 函数
def SCAN_attention(query, context, smooth=9.0, eps=1e-8):
    """
    query: (batch_size, queryL, dim)
    context: (batch_size, sourceL, dim)
    """
    # 计算注意力分数
    attn = torch.bmm(context, query.permute(0, 2, 1))  # (batch_size, sourceL, queryL)
    attn = F.leaky_relu(attn, 0.1)
    attn = l2norm(attn, dim=2)

    # 应用 softmax 获取注意力权重
    attn = attn.permute(0, 2, 1)  # (batch_size, queryL, sourceL)
    attn = F.softmax(attn * smooth, dim=2)

    # 计算加权上下文
    weighted_context = torch.bmm(attn, context)  # (batch_size, queryL, dim)
    return l2norm(weighted_context, dim=-1)

def l2norm(X, dim, eps=1e-8):
    norm = torch.pow(X, 2).sum(dim=dim, keepdim=True).sqrt() + eps
    X = torch.div(X, norm)
    return X

def l2norm_glo(X, dim=-1, eps=1e-8):
    """L2-normalize columns of X"""
    norm = torch.pow(X, 2).sum(dim=dim, keepdim=True).sqrt() + eps
    X = torch.div(X, norm)
    return X, norm


class TextSA(nn.Module):
    """
    Build global text representations by self-attention.
    Args: - local: local word embeddings, shape: (batch_size, L, 1024)
          - raw_global: raw text by averaging words, shape: (batch_size, 1024)
    Returns: - new_global: final text by self-attention, shape: (batch_size, 1024).
    """

    def __init__(self, embed_dim, dropout_rate):
        super(TextSA, self).__init__()

        self.embedding_local = nn.Sequential(nn.Linear(embed_dim, embed_dim),
                                             nn.Tanh(), nn.Dropout(dropout_rate))
        self.embedding_global = nn.Sequential(nn.Linear(embed_dim, embed_dim),
                                              nn.Tanh(), nn.Dropout(dropout_rate))
        self.embedding_common = nn.Sequential(nn.Linear(embed_dim, 1))

        self.init_weights()
        self.softmax = nn.Softmax(dim=1)

    def init_weights(self):
        for embeddings in self.children():
            for m in embeddings:
                if isinstance(m, nn.Linear):
                    r = np.sqrt(6.) / np.sqrt(m.in_features + m.out_features)
                    m.weight.data.uniform_(-r, r)
                    m.bias.data.fill_(0)
                elif isinstance(m, nn.BatchNorm1d):
                    m.weight.data.fill_(1)
                    m.bias.data.zero_()

    def forward(self, local, raw_global):
        # compute embedding of local words and raw global text
        l_emb = self.embedding_local(local)
        g_emb = self.embedding_global(raw_global)

        # compute the normalized weights, shape: (batch_size, L)
        g_emb = g_emb.unsqueeze(1).repeat(1, l_emb.size(1), 1)
        common = l_emb.mul(g_emb)
        weights = self.embedding_common(common).squeeze(2)
        weights = self.softmax(weights)

        # compute final text, shape: (batch_size, 1024)
        new_global = (weights.unsqueeze(2) * local).sum(dim=1)
        new_global = l2norm(new_global, dim=-1)

        return new_global


# latest_util.py
class SimilarityComputer(nn.Module):
    """计算全局和局部相似度矩阵（改进版）"""
    def __init__(self, embed_dim, sim_dim=256, mode="train", num_self_layers=2):
        super(SimilarityComputer, self).__init__()
        self.sim_dim = sim_dim
        self.mode = mode

        self.t_global_w = TextSA(embed_dim, 0.4)
        self.dropout = nn.Dropout(0.4)
        self.tanh = nn.Tanh()
        self.softmax = nn.Softmax(dim=-1)

        self.emb_local_li = nn.Linear(embed_dim, embed_dim)
        self.emb_local_bn = nn.BatchNorm1d(36)
        self.emb_global_li = nn.Linear(embed_dim, embed_dim)
        self.emb_global_bn = nn.BatchNorm1d(embed_dim)
        self.emb_common = nn.Linear(embed_dim, 1)

        # 全局特征投影层
        self.global_proj = nn.Linear(embed_dim, embed_dim)
        # self.sim_enc = EncoderSimilarity(embed_dim, sim_dim)

        self.sim_tranloc_wv = nn.Sequential(
            nn.Linear(embed_dim, sim_dim),
            nn.ReLU(),
        )
        self.sim_tranloc_wt = nn.Sequential(nn.Linear(embed_dim, sim_dim),
            nn.ReLU(),
        )
        self.sim_tranglo_wg = nn.Sequential(
            nn.Linear(embed_dim, sim_dim),
            nn.ReLU(),
        )
        self.relu = nn.ReLU()

        # 初始化权重
        self.init_weights()

    def init_weights(self):
        for m in self.children():
            if isinstance(m, nn.Linear):
                r = np.sqrt(6.) / np.sqrt(m.in_features + m.out_features)
                m.weight.data.uniform_(-r, r)
                m.bias.data.fill_(0)
            elif isinstance(m, nn.BatchNorm1d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

    def forward(self, attention_mask, global_img, global_text, local_img, local_text):
        """
        改进的相似度计算前向传播：
        0. 根据attention_mask准确计算每个文本的有效长度
        1. 添加L2归一化确保特征稳定性
        2. 优化SCAN注意力计算流程
        3. 修正维度变换逻辑
        """
        n_image = local_img.size(0)
        n_caption = local_text.size(0)
        # 获取有效的文本长度
        text_lengths = attention_mask.sum(dim=-1)

        # === 相似度计算 ===
        sim_t_list = []
        sim_v_list = []
        global_sim_list = []

        for i in range(n_caption):
            n_words = text_lengths[i]  # [B] 当前文本的有效长度
            text_feat = local_text[i, :n_words, :].unsqueeze(0)
            # text_feat = local_text[i].unsqueeze(0)
            text_i_expand = text_feat.repeat(n_image, 1, 1)

            # 双向SCAN注意力  [B, L_text, D]
            text_context = SCAN_attention(text_feat.repeat(n_image, 1, 1), local_img, smooth=4.0)  # [B, M, D]
            sim_loc_t = torch.pow(torch.sub(text_context, text_i_expand), 2)
            sim_loc_t = l2norm(self.sim_tranloc_wt(sim_loc_t), dim=-1)
            sim_t_list.append(sim_loc_t)

            # text_ave_feat = torch.mean(text_feat, 1)
            text_glo_feat = self.t_global_w(text_feat, global_text)
            img_context = SCAN_attention(local_img, text_i_expand, smooth=9.0)  # [B, num_crops, D]
            # 计算相似度矩阵  [B, N_crop, D]
            sim_loc_v = torch.pow(torch.sub(img_context, local_img), 2)
            sim_loc_v = l2norm(self.sim_tranloc_wv(sim_loc_v), dim=-1)

            # === 全局相似度计算 ===
            # cap_glo4par_i = cap_glo_i.repeat(36, 1).unsqueeze(0)
            sim_glo = torch.pow(torch.sub(global_img, text_glo_feat), 2)
            sim_glo = l2norm(self.sim_tranglo_wg(sim_glo), dim=-1)

            global_sim_list.append(sim_glo)
            sim_golo_v = torch.cat([sim_glo.unsqueeze(1), sim_loc_v], 1)
            sim_v_list.append(sim_golo_v)

        return sim_t_list, sim_v_list


class SelfReasoning(nn.Module):
    """自推理模块"""
    def __init__(self, sim_dim):
        super(SelfReasoning, self).__init__()
        self.graph_query_w = nn.Linear(sim_dim, sim_dim)
        self.graph_key_w = nn.Linear(sim_dim, sim_dim)
        self.sim_graph_w = nn.Linear(sim_dim, sim_dim)
        self.relu = nn.ReLU()
        self.init_weights()

    def forward(self, sim_emb):
        sim_query = self.graph_query_w(sim_emb)
        sim_key = self.graph_key_w(sim_emb)
        sim_edge = torch.softmax(torch.bmm(sim_query, sim_key.permute(0, 2, 1)), dim=-1)
        sim_self = torch.bmm(sim_edge, sim_emb)
        return self.relu(self.sim_graph_w(sim_self))

    def init_weights(self):
        for m in self.children():
            if isinstance(m, nn.Linear):
                r = np.sqrt(6.) / np.sqrt(m.in_features + m.out_features)
                m.weight.data.uniform_(-r, r)
                m.bias.data.fill_(0)
            elif isinstance(m, nn.BatchNorm1d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()


class MultiPositiveContrastiveLoss_old(nn.Module):
    """
    Compute contrastive loss
    """
    def __init__(self, margin=0.15, max_violation=True, alpha=0.5, temperature=0.07):
        super(MultiPositiveContrastiveLoss, self).__init__()
        self.margin = margin
        self.max_violation = max_violation
        # self.alpha = alpha
        # self.temperature = temperature
        # self.cross_entropy = nn.CrossEntropyLoss()

    def forward(self, outputs):
        # compute image-sentence score matrix
        """使用相似度矩阵计算损失"""
        scores = outputs["sim_matrix"]  # (B, B)
        diagonal = scores.diag().view(scores.size(0), 1)
        d1 = diagonal.expand_as(scores)
        d2 = diagonal.t().expand_as(scores)

        # compare every diagonal score to scores in its column
        # caption retrieval
        cost_s = (self.margin + scores - d1).clamp(min=0)
        # compare every diagonal score to scores in its row
        # image retrieval
        cost_im = (self.margin + scores - d2).clamp(min=0)

        # clear diagonals  单卡训练是这个
        # mask = torch.eye(scores.size(0)) > .5
        # if torch.cuda.is_available():
        #     I = mask.to('cuda:0')

        # 多卡训练替换这个
        mask = torch.eye(scores.size(0), device=scores.device, dtype=torch.bool)
        I = mask

        cost_s = cost_s.masked_fill_(I, 0)
        cost_im = cost_im.masked_fill_(I, 0)

        # keep the maximum violating negative for each query
        if self.max_violation:
            cost_s = cost_s.max(1)[0]
            cost_im = cost_im.max(0)[0]
        contrast_loss = cost_s.sum() + cost_im.sum()

        return contrast_loss



class MultiPositiveContrastiveLoss_old1(nn.Module):
    """
    Compute contrastive loss
    """
    def __init__(self, margin=0.10, temperature=0.07, use_softplus=True):
        super(MultiPositiveContrastiveLoss_old1, self).__init__()
        self.margin = margin
        self.temperature = temperature
        self.use_softplus = use_softplus

    def forward(self, outputs):
        # compute image-sentence score matrix
        """使用相似度矩阵计算损失"""
        scores = outputs["sim_matrix"]  # (B, B)
        diagonal = scores.diag().view(scores.size(0), 1)
        d1 = diagonal.expand_as(scores)
        d2 = diagonal.t().expand_as(scores)
        mask = torch.eye(scores.size(0), device=scores.device, dtype=torch.bool)

        # compare every diagonal score to scores in its column
        # caption retrieval
        cost_s = (self.margin + scores - d1).clamp(min=0)
        # compare every diagonal score to scores in its row
        # image retrieval
        cost_im = (self.margin + scores - d2).clamp(min=0)

        cost_s = cost_s.masked_fill_(mask, 0.0)
        cost_im = cost_im.masked_fill_(mask, 0.0)

        if self.use_softplus:
            # 比 max 更平滑，减少难负例绑架
            loss_s = torch.logsumexp(cost_s / self.temperature, dim=1) * self.temperature
            loss_im = torch.logsumexp(cost_im / self.temperature, dim=0) * self.temperature
        else:
            # 退化为“平均违反量”，比 max 稳
            n_s = (~mask).sum(1).clamp(min=1).float()
            n_im = (~mask).sum(0).clamp(min=1).float()
            loss_s = cost_s.sum(1) / n_s
            loss_im = cost_im.sum(0) / n_im

        contrast_loss = loss_s.sum() + loss_im.sum()
        return contrast_loss



class MultiPositiveContrastiveLoss(nn.Module):
    """
    Compute contrastive loss
    """
    def __init__(self, margin=0.15, temperature=0.07, use_softplus=True):
        super(MultiPositiveContrastiveLoss, self).__init__()
        self.margin = margin
        self.temperature = temperature
        self.use_softplus = use_softplus

    def forward(self, outputs):
        # compute image-sentence score matrix
        """使用相似度矩阵计算损失"""
        scores = outputs["sim_matrix"]  # (B, B)
        diagonal = scores.diag().view(scores.size(0), 1)
        d1 = diagonal.expand_as(scores)
        d2 = diagonal.t().expand_as(scores)
        mask = torch.eye(scores.size(0), device=scores.device, dtype=torch.bool)

        # compare every diagonal score to scores in its column
        # caption retrieval
        cost_s = (self.margin + scores - d1).clamp(min=0)
        # compare every diagonal score to scores in its row
        # image retrieval
        cost_im = (self.margin + scores - d2).clamp(min=0)

        cost_s = cost_s.masked_fill_(mask, 0.0)
        cost_im = cost_im.masked_fill_(mask, 0.0)

        if self.use_softplus:
            # 鲁棒 logsumexp：只让真正违反 margin 的负样本参与聚合
            loss_s = self._robust_logsumexp(cost_s, dim=1)
            loss_im = self._robust_logsumexp(cost_im, dim=0)
        else:
            # 退化为“平均违反量”，比 max 稳
            n_s = (~mask).sum(1).clamp(min=1).float()
            n_im = (~mask).sum(0).clamp(min=1).float()
            loss_s = cost_s.sum(1) / n_s
            loss_im = cost_im.sum(0) / n_im

        contrast_loss = loss_s.sum() + loss_im.sum()
        return contrast_loss

    def _robust_logsumexp(self, cost, dim):
        """只让 cost > 0 的位置参与 logsumexp，避免零值稀释梯度"""
        valid = cost > 1e-6
        has_valid = valid.any(dim=dim, keepdim=True)

        logits = cost / self.temperature
        logits = logits.masked_fill(~valid, float('-inf'))
        logits = logits.masked_fill(~has_valid.expand_as(logits), 0.0)

        lse = torch.logsumexp(logits, dim=dim) * self.temperature
        lse = lse * has_valid.squeeze(dim).float()
        return lse


class IntraModalMetricConsistencyLoss(nn.Module):
    """模态内度量一致性损失: 约束图像-图像和文本-文本相似度的一致性"""
    def __init__(self, margin=0.2):
        super(IntraModalMetricConsistencyLoss, self).__init__()
        self.margin = margin

    def forward(self, image_features, text_features):
        """
        参数:
            image_features: 图像特征 [B, D]
            text_features: 文本特征 [B, D]
        返回:
            loss: 模态内一致性损失值
        """
        batch_size = image_features.size(0)

        # 计算图像模态内相似度矩阵 S(I_i, I_j)
        image_sim = torch.matmul(image_features, image_features.t())  # [B, B]

        # 计算文本模态内相似度矩阵 S(T_i, T_j)
        text_sim = torch.matmul(text_features, text_features.t())  # [B, B]

        # 计算相似度差异的 L2 范数（ ||S(I_i,I_j) - S(T_j,T_i)||_2^2）
        # 注意：文本相似度矩阵需要转置以匹配 S(T_j, T_i)
        diff = torch.norm(image_sim - text_sim.t(), p=2, dim=1)  # [B,]

        # 应用 hinge loss: [diff - margin]_+
        loss = torch.clamp(diff - self.margin, min=0.0)

        # 归一化：除以 batch_size 的平方（|B_re|^2）
        loss = loss.sum() / (batch_size ** 2)

        return loss


class TextTransformer(nn.Module):
    def __init__(self, d_model=512, nhead=4, num_layers=3):
        """
        文本Transformer处理模块
        参数:
        - d_model: 特征维度 (默认512)
        - nhead: 注意力头数 (默认8)
        - num_layers: Transformer层数 (默认3)
        """
        super(TextTransformer, self).__init__()

        # 创建3层Transformer编码器
        encoder_layer = TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,  # FFN隐藏层维度
            dropout=0.1,
            activation='gelu',
            batch_first=True  # 使用(B, S, C)格式
        )
        self.transformer = TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=num_layers
        )

        # 可选的CLS位置编码（增强第一个位置的重要性）
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.cls_token, mean=0, std=0.02)

    def forward(self, x):
        """
        前向传播
        参数:
        x: 输入特征 [B, 5, 77, 512]
        返回:
        全局文本特征 [B*5, 512]
        """
        B, N, S, D = x.shape  # [batch, 5, 序列长77, 特征512]
        # 1. 维度重组: [B, 5, 77, 512] -> [B*5, 77, 512]
        x = x.view(B * N, S, D)
        # 2. 添加可学习的CLS标记 (可选)
        cls_tokens = self.cls_token.expand(B * N, -1, -1)  # [B*5, 1, 512]
        x = torch.cat([cls_tokens, x], dim=1)  # 现在序列长度=78
        # 3. 通过Transformer编码器
        x = self.transformer(x)  # 输出 [B*5, 78, 512]
        # 4. 提取第一个位置(CLS)作为全局表示
        global_feats = x[:, 0, :]  # [B*5, 512]
        return global_feats


# 初始化权重
def init_weights(m):
    """特殊参数初始化"""
    if isinstance(m, (nn.Conv2d, nn.Conv1d)):
        nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
        if m.bias is not None:
            nn.init.zeros_(m.bias)



# ===== 核心模块实现 =====
import math
class ResidualFFNBlock(nn.Module):
    """Pre-LN 残差 FFN：x + gate * MLP(LN(x))；fc2 零初始化 → 初始严格恒等"""
    def __init__(self, dim, expansion=4, dropout=0.1):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim * expansion)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(dim * expansion, dim)
        self.gate = nn.Parameter(torch.ones(1))  # fc2 已零初始化，gate 无需压低
        nn.init.kaiming_uniform_(self.fc1.weight, a=math.sqrt(5))
        nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.fc2.weight)  # 关键：零初始化，保证初始恒等
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x):
        h = self.fc2(self.dropout(self.act(self.fc1(self.norm(x)))))
        return x + self.gate * h


class StrongProjectionHead(nn.Module):
    """Pre-LN 残差投影头，替代原两层 MLP；embed_dim 需等于 CLIP 输出维度(512)"""
    def __init__(self, embed_dim=512, num_blocks=2, expansion=4, dropout=0.1):
        super().__init__()
        self.blocks = nn.ModuleList(
            [ResidualFFNBlock(embed_dim, expansion, dropout) for _ in range(num_blocks)])
        self.final_norm = nn.LayerNorm(embed_dim)  # Pre-LN 堆叠后稳定输出范数

    def forward(self, x):
        for blk in self.blocks:
            x = blk(x)
        return self.final_norm(x)


class GlobalFourierPath(nn.Module):
    """全局路径信息"""
    def __init__(self, clip_model, embed_dim=512):
        super().__init__()
        self.clip = clip_model
        self.embed_dim = embed_dim

        self.image_global_proj = StrongProjectionHead(embed_dim=embed_dim, num_blocks=2)

        # self.image_global_proj = nn.Sequential(
        #     nn.Linear(512, embed_dim),
        #     nn.BatchNorm1d(embed_dim),
        #     nn.ReLU(),
        #     nn.Dropout(p=0.1),
        #     nn.Linear(embed_dim, embed_dim)
        # )
        self.init_weights()

    def init_weights(self):
        for m in self.children():
            if isinstance(m, nn.Linear):
                r = np.sqrt(6.) / np.sqrt(m.in_features + m.out_features)
                m.weight.data.uniform_(-r, r)
                m.bias.data.fill_(0)
            elif isinstance(m, nn.BatchNorm1d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

    def forward(self, global_img):
        # 原始CLIP特征
        with torch.no_grad():
            orig_clip_feat = self.clip.encode_image(global_img)

        orig_clip_feat = self.image_global_proj(orig_clip_feat)

        return orig_clip_feat
        # return nn.Linear(fused_feat.size(1), self.embed_dim, device=fused_feat.device)(fused_feat)


class LocalWaveletPath(nn.Module):
    """局部小波路径：增强细节信息"""
    def __init__(self, clip_model, embed_dim, num_crops):
        super().__init__()
        self.clip = clip_model
        self.embed_dim = embed_dim
        self.num_crops = num_crops
        self.image_local_proj = StrongProjectionHead(embed_dim=embed_dim, num_blocks=2)

        # self.image_local_proj = nn.Sequential(
        #     nn.Linear(512, embed_dim),
        #     nn.BatchNorm1d(embed_dim),
        #     nn.ReLU(),
        #     nn.Dropout(p=0.1),
        #     nn.Linear(embed_dim, embed_dim)
        # )
        self.init_weights()

    def init_weights(self):
        for m in self.children():
            if isinstance(m, nn.Linear):
                r = np.sqrt(6.) / np.sqrt(m.in_features + m.out_features)
                m.weight.data.uniform_(-r, r)
                m.bias.data.fill_(0)
            elif isinstance(m, nn.BatchNorm1d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

    def forward(self, crops):
        """crops: [B, num_crops, 3, 224, 224]"""
        batch_size = crops.size(0)
        enhanced_feats = []
        local_feats = []

        for i in range(self.num_crops):
            crop = crops[:, i]

            # 原始CLIP特征
            with torch.no_grad():
                orig_feat = self.clip.encode_image(crop)

            local_feats.append(self.image_local_proj(orig_feat))

        return torch.stack(local_feats, dim=1)


class LayerNorm(nn.LayerNorm):
    """Subclass torch's LayerNorm to handle fp16."""
    def forward(self, x: torch.Tensor):
        orig_type = x.dtype
        ret = super().forward(x.type(torch.float32))
        return ret.type(orig_type)


import torch.nn.functional as F
from timm.models.layers import trunc_normal_
class ConvScaleDown(nn.Module):
    """卷积下采样模块（替代插值操作）"""
    def __init__(self, in_chans=3, out_chans=768, scale_factor=8):
        super().__init__()
        # 计算卷积核大小和步幅
        kernel_size = scale_factor
        stride = scale_factor

        self.conv = nn.Conv2d(in_chans, out_chans, kernel_size=kernel_size,
                              stride=stride, bias=False)
        # self.bn = nn.BatchNorm2d(out_chans)
        # self.relu = nn.ReLU(inplace=True)  # 启用inplace

    def forward(self, x):
        return self.conv(x)  # 恢复特征增强


class TextEncoder(nn.Module):
    """文本编码器：加载预训练双语BERT + 语义增强"""
    def __init__(self, embed_dim=768, model_name="bert-base-uncased"):  # 使用中英双语预训练模型
        super().__init__()
        # 加载预训练模型而非随机初始化
        self.embed_dim = embed_dim
        self.bert = AutoModel.from_pretrained(
            "./my_bert",  # 替换为实际路径
            local_files_only=True  # 强制离线加载
        )
        # 冻结BERT所有参数（关键修改）
        for param in self.bert.parameters():
            param.requires_grad = False
        # 解冻最后3层
        # for layer in self.bert.encoder.layer[-3:]:
        #     for param in layer.parameters():
        #         param.requires_grad = True

        # 语义增强模块（兼容BERT输出维度）
        hidden_dim = self.bert.config.hidden_size  # 动态获取预训练模型的隐藏层维度
        # 添加投影层统一维度为512
        self.pro_lo = nn.Sequential(
            nn.Linear(768, embed_dim),
            nn.BatchNorm1d(248),
            nn.ReLU(),
            nn.Dropout(p=0.1),
            nn.Linear(embed_dim, embed_dim)
        )
        self.pro_go = nn.Sequential(
            nn.Linear(768, self.embed_dim),
            nn.BatchNorm1d(self.embed_dim),
            nn.ReLU(),
            nn.Dropout(p=0.1),
            nn.Linear(embed_dim, embed_dim)
        )

        self.init_weights()

    def init_weights(self):
        for m in self.children():
            if isinstance(m, nn.Linear):
                r = np.sqrt(6.) / np.sqrt(m.in_features + m.out_features)
                m.weight.data.uniform_(-r, r)
                m.bias.data.fill_(0)
            elif isinstance(m, nn.BatchNorm1d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

    def get_bert_finetune_params(self):
        """返回最后3层BERT参数（需要小学习率）"""
        params = []
        for layer in self.bert.encoder.layer[-3:]:
            params.extend(layer.parameters())
        return params

    def forward(self, texts, attention_mask):
        B, num_texts, seq_len = texts.shape
        # 展平批次和文本数量维度
        flat_texts = texts.view(B * num_texts, seq_len)
        flat_mask = attention_mask.view(B * num_texts, seq_len)
        # 添加token_type_ids（双语任务需区分语言）
        token_type_ids = torch.zeros_like(flat_texts)  # 单句任务默认全0

        # BERT前向传播
        outputs = self.bert(
            input_ids=flat_texts,
            attention_mask=flat_mask,
            token_type_ids=token_type_ids,
            return_dict=True
        )

        last_hidden_state = outputs.last_hidden_state  # (B*num_texts, seq_len, hidden_dim)
        # 根据attention mask过滤[PAD] token的特征
        # 将mask扩展为与hidden_state相同的维度，用于元素级乘法
        mask_expanded = flat_mask.unsqueeze(-1).expand_as(last_hidden_state).float()
        # 应用mask，将[PAD] token的特征置为零
        masked_hidden_state = last_hidden_state * mask_expanded

        # 提取全局文本特征 ([CLS] token)
        global_text_feats = masked_hidden_state[:, 0, :]  # (B*num_texts, 768)
        # 提取局部文本特征 (所有 tokens)
        local_text_feats = masked_hidden_state  # (B*num_texts, seq_len, 768)

        # 投影到512维
        global_text_feats = self.pro_go(global_text_feats)  # (B*num_texts, 512)
        local_text_feats = self.pro_lo(local_text_feats)  # (B*num_texts, seq_len, 512)

        # 重塑维度 (B, num_texts=1, 512) 和 (B, num_texts=1, seq_len, 512)
        global_text_feats = global_text_feats.view(B, num_texts, -1)
        local_text_feats = local_text_feats.view(B, num_texts, seq_len, -1)

        return global_text_feats, local_text_feats


def set_seed(seed):
    print(f"Setting seed {seed}")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal, Independent
from torch.autograd import Function
import numpy as np


class MutualInformationEstimator(nn.Module):
    """
    互信息估计器：使用InfoNCE和Jensen-Shannon估计器
    引用：ICML 2024 "Cross-Modal Mutual Information Maximization"
    """
    def __init__(self, embed_dim, temperature=0.1):
        super().__init__()
        self.temperature = temperature
        self.projector = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, embed_dim)
        )
        self.init_weights()

    def init_weights(self):
        for m in self.children():
            if isinstance(m, nn.Linear):
                r = np.sqrt(6.) / np.sqrt(m.in_features + m.out_features)
                m.weight.data.uniform_(-r, r)
                m.bias.data.fill_(0)
            elif isinstance(m, nn.BatchNorm1d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

    def info_nce_loss(self, visual_feats, text_feats):
        """InfoNCE互信息估计"""
        batch_size = visual_feats.size(0)

        # 投影到相同空间
        v = self.projector(visual_feats)
        t = self.projector(text_feats)

        # 归一化
        v = F.normalize(v, p=2, dim=1)
        t = F.normalize(t, p=2, dim=1)

        # 计算相似度矩阵
        logits = torch.matmul(v, t.t()) / self.temperature

        # 创建标签
        labels = torch.arange(batch_size, device=v.device)

        # 对称InfoNCE损失
        loss_i2t = F.cross_entropy(logits, labels)
        loss_t2i = F.cross_entropy(logits.t(), labels)

        return (loss_i2t + loss_t2i) / 2

    def jsd_mi_estimator(self, visual_feats, text_feats):
        """
        Jensen-Shannon散度互信息估计器
        更稳定且偏差较小
        """
        # 联合分布样本
        joint_pairs = torch.cat([visual_feats, text_feats], dim=1)

        # 边缘分布样本（打乱配对）
        shuffled_idx = torch.randperm(text_feats.size(0))
        marginal_pairs = torch.cat([visual_feats, text_feats[shuffled_idx]], dim=1)

        # 使用判别器区分联合分布和边缘分布
        joint_score = self.discriminator(joint_pairs)
        marginal_score = self.discriminator(marginal_pairs)

        # JSD互信息估计
        mi_estimate = F.softplus(joint_score) - F.softplus(marginal_score)
        return -mi_mean()  # 最大化互信息


class CrossModalDistributionAlignerPerComponent(nn.Module):
    """逐分量跨模态分布对齐网络
    每个分量有独立的投影网络和MI估计器，避免参数共享导致的分量混淆
    """
    def __init__(self, embed_dim):
        super().__init__()
        self.embed_dim = embed_dim

        # 分布变换网络（每个分量独立）
        self.distribution_proj = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.BatchNorm1d(embed_dim),
            nn.ReLU(),
            nn.Dropout(p=0.1),
            nn.Linear(embed_dim, embed_dim),
        )

        # 互信息估计器（每个分量独立）
        self.mi_estimator = MutualInformationEstimator(embed_dim)

        self._init_weights()

    def _init_weights(self):
        for m in self.children():
            if isinstance(m, nn.Linear):
                r = np.sqrt(6.) / np.sqrt(m.in_features + m.out_features)
                m.weight.data.uniform_(-r, r)
                m.bias.data.fill_(0)
            elif isinstance(m, nn.BatchNorm1d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

    def wasserstein_distance(self, mu1, mu2, logvar1, logvar2):
        """计算两个高斯分布之间的2-Wasserstein距离
        输入: mu1 [B, D], mu2 [B, D]; logvar1 [B, D], logvar2 [B, D]
        输出: 标量距离（batch平均）
        """
        var1 = torch.exp(logvar1)
        var2 = torch.exp(logvar2)
        mean_diff = torch.norm(mu1 - mu2, p=2, dim=-1).pow(2)
        trace_term = torch.sum(var1 + var2 - 2 * torch.sqrt(var1 * var2), dim=-1)
        return (mean_diff + trace_term).mean()

    def forward(self, mu_img, mu_txt, logvar_img, logvar_txt):
        """逐分量分布对齐
        输入:
            mu_img: [B, D] 图像分量的均值（expand后）
            mu_txt: [B, D] 文本分量的均值（expand后）
            logvar_img: [B, D] 图像分量的对数方差（expand后）
            logvar_txt: [B, D] 文本分量的对数方差（expand后）
        输出:
            aligned_img: [B, D]
            aligned_txt: [B, D]
            align_loss: 标量
        """
        B, D = mu_img.shape

        # 1. Wasserstein距离对齐损失
        w_dist = self.wasserstein_distance(mu_img, mu_txt, logvar_img, logvar_txt)

        # 2. 互信息最大化
        # mi_loss = self.mi_estimator.info_nce_loss(mu_img, mu_txt)

        # 3. 分布投影
        aligned_img = self.distribution_proj(mu_img)   # [B, D]
        aligned_txt = self.distribution_proj(mu_txt)   # [B, D]

        # 4. 组合损失
        # total_align_loss = w_dist + mi_loss
        total_align_loss = w_dist

        return aligned_img, aligned_txt, total_align_loss



"""
GaussianMixtureDistributionCalibration —— Per-batch GMM + Sinkhorn软匹配

相比原p9l4版（全局参数+MoCo动量）的核心改动：
1. 移除 register_buffer 全局参数（global_mu/logvar/pi, gmm_initialized）
2. 移除 _momentum_update_global 方法
3. forward 中直接使用 per-batch EM 结果（不再动量更新、不再重算gamma）
4. Sinkhorn 代价矩阵和边际分布均使用 per-batch EM 结果
5. 保留：可学习 sinkhorn_epsilon（sigmoid约束）、Sinkhorn软耦合、软目标对齐、
         互补性正则化、不确定性感知加权重建、梯度裁剪

梯度链路：
Loss → dL/d(对齐) → dL/d(T_row) → dL/d(epsilon) ✅（epsilon 可学习）
component_aligners: 有梯度（经 T_row 回传）
Per-batch EM 参数: 无梯度（EM 不可微，与原版一致）
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from itertools import permutations as _permutations


class GDCM(nn.Module):
    """Per-batch GMM-EM + Sinkhorn 软最优传输校准模块
    改进记录：
    ┌──────────────────────────────────────────────────────────────────────────┐
    │ 【改进点3】规范排序防标签切换                                          │
    │   → EM 后按 mu 的 L2 范数升序排列分量编号                             │
    │   → 保证不同 batch 中同一语义角色对应同一编号 → aligner 可专化        │
    │   → 无状态、无跨 batch 依赖，仅一次 argsort                            │
    │                                                                          │
    │ 【改进点5】代价矩阵向量化                                              │
    │   → 去掉 _compute_cost_matrix 的双重 for 循环                         │
    │   → 利用广播机制一次算出 K×K 代价矩阵，更简洁也更高效                 │
    │                                                                          │
    │ 【改进点6】极小 epsilon 使 Sinkhorn 退化为近似硬匹配                    │
    │   → epsilon 范围 [0.001, 0.1]，默认 0.01                                │
    │   → T 接近 one-hot，软目标 ≈ 硬目标，幽灵分量问题消失                  │
    │   → 保持可微性，梯度链路完整                                            │
    │   → 去掉 warmup 机制，epsilon 直接从较小值开始学习                      │
    └──────────────────────────────────────────────────────────────────────────┘

    梯度链路：
    Loss → dL/d(对齐) → dL/d(T_row) → dL/d(epsilon) ✅（epsilon 可学习）
    Per-batch GMM 参数: EM 不可微，无梯度回传
    component_aligners: 有梯度（经 T_row 回传）
    """
    def __init__(self, embed_dim, num_components=2, max_em_iters=16, tol=1e-6,
                 sinkhorn_iters=20, delta_img=1.0, delta_txt=1.0):
        """
        Args:
            embed_dim: 特征维度
            num_components: GMM 分量数（默认 2）
            max_em_iters: EM 最大迭代次数
            tol: EM 收敛阈值
            sinkhorn_iters: Sinkhorn 迭代次数
        """
        super().__init__()
        self.embed_dim = embed_dim
        self.num_components = num_components
        self.max_em_iters = max_em_iters
        self.tol = tol

        # Sinkhorn 迭代次数
        self.sinkhorn_iters = sinkhorn_iters

        # sinkhorn_epsilon 固定为 0.05
        self.sinkhorn_epsilon = 0.05

        # 互补性正则化权重
        self.orthogonality_weight = 1.0
        self.separation_weight = 1.0
        self.delta_img = delta_img
        self.delta_txt = delta_txt

        # 逐分量跨模态对齐网络
        self.component_aligners = nn.ModuleList([
            CrossModalDistributionAlignerPerComponent(embed_dim)
            for _ in range(num_components)
        ])

        # 特征重建增强网络
        self.feature_enhancer = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.BatchNorm1d(embed_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(embed_dim, embed_dim),
        )

        # 可学习的门控参数
        self.reconstruct_gate = nn.Parameter(torch.tensor(0.5))

        self._init_weights()

    # ==================== 可学习参数的约束访问 ====================



    def get_param_groups(self):
        """返回可学习参数的 param_group（epsilon 已固定，无额外参数组）"""
        return []

    def _init_weights(self):
        for m in self.children():
            if isinstance(m, nn.Linear):
                r = np.sqrt(6.) / np.sqrt(m.in_features + m.out_features)
                m.weight.data.uniform_(-r, r)
                m.bias.data.fill_(0)
            elif isinstance(m, nn.BatchNorm1d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

    # ==================== GMM-EM 相关方法 ====================

    def _initialize_parameters(self, features):
        """K-means++ 风格的参数初始化"""
        B, D = features.shape
        device = features.device

        indices = torch.randint(0, B, (1,))
        mu = features[indices].clone()

        for k in range(1, self.num_components):
            distances = torch.cdist(features, mu, p=2)
            min_distances = distances.min(dim=1)[0]
            probabilities = min_distances.pow(2)
            probabilities /= probabilities.sum()
            new_idx = torch.multinomial(probabilities, 1)
            mu = torch.cat([mu, features[new_idx]], dim=0)

        pi = torch.ones(self.num_components, device=device) / self.num_components
        global_var = features.var(dim=0, unbiased=False)
        logvar = torch.log(global_var + 1e-8).unsqueeze(0).repeat(self.num_components, 1)

        return pi, mu, logvar

    def _e_step(self, features, pi, mu, logvar):
        """E 步：计算后验概率"""
        B, D = features.shape
        K = pi.shape[0]
        device = features.device

        log_likelihood = torch.zeros(B, K, device=device)
        for k in range(K):
            diff = features - mu[k]
            var = torch.exp(logvar[k])
            log_det = torch.sum(logvar[k])
            precision = 1.0 / (var + 1e-8)
            mahalanobis = torch.sum(diff * diff * precision.unsqueeze(0), dim=1)
            const_term = -0.5 * D * math.log(2 * math.pi)
            log_likelihood[:, k] = const_term - 0.5 * log_det - 0.5 * mahalanobis

        log_weighted = log_likelihood + torch.log(pi.unsqueeze(0) + 1e-10)
        log_gamma = log_weighted - torch.logsumexp(log_weighted, dim=1, keepdim=True)
        gamma = torch.exp(log_gamma)
        return gamma

    def _m_step(self, features, gamma):
        """M 步：更新 GMM 参数"""
        B, D = features.shape
        K = gamma.shape[1]
        device = features.device

        Nk = torch.sum(gamma, dim=0)
        pi_new = (Nk + 1e-10) / (B + 1e-10 * K)

        mu_new = torch.zeros(K, D, device=device)
        logvar_new = torch.zeros(K, D, device=device)

        for k in range(K):
            if Nk[k] > 1e-8:
                weighted_sum = torch.sum(gamma[:, k].unsqueeze(1) * features, dim=0)
                mu_new[k] = weighted_sum / Nk[k]
                diff = features - mu_new[k].unsqueeze(0)
                weighted_var = torch.sum(gamma[:, k].unsqueeze(1) * diff.pow(2), dim=0)
                variance = weighted_var / Nk[k] + 1e-8
                logvar_new[k] = torch.log(variance)
            else:
                mu_new[k] = features[torch.randint(0, B, (1,))]
                logvar_new[k] = torch.log(torch.ones(D, device=device) * 0.01)

        return pi_new, mu_new, logvar_new

    def _compute_elbo(self, features, pi, mu, logvar, gamma):
        """计算 ELBO 用于收敛判断"""
        B, D = features.shape
        K = pi.shape[0]

        log_likelihood = torch.zeros(B, K, device=features.device)
        for k in range(K):
            diff = features - mu[k]
            var = torch.exp(logvar[k])
            log_det = torch.sum(logvar[k])
            precision = 1.0 / (var + 1e-8)
            mahalanobis = torch.sum(diff * diff * precision.unsqueeze(0), dim=1)
            const_term = -0.5 * D * math.log(2 * math.pi)
            log_likelihood[:, k] = const_term - 0.5 * log_det - 0.5 * mahalanobis

        log_joint = torch.sum(gamma * (torch.log(pi.unsqueeze(0) + 1e-10) + log_likelihood))
        log_posterior = torch.sum(gamma * torch.log(gamma + 1e-10))
        elbo = (log_joint - log_posterior) / B
        return elbo

    def _canonical_sort(self, pi, mu, logvar, gamma):
        """【改进点3】规范排序：按 mu 的 L2 范数升序排列分量

        防止标签切换（label switching）：
        不同 batch 的 EM 可能将同一语义角色分配到不同分量编号，
        导致 component_aligners[k] 在不同 batch 中处理不同角色的分布，
        无法学到稳定的专化映射。

        排序是无状态的确定性操作，仅一次 argsort，无额外开销。
        K=2 时只有两种排列，按范数排序即可唯一确定。
        """
        norms = mu.norm(dim=1)  # [K]
        sorted_idx = norms.argsort()  # 升序

        pi = pi[sorted_idx]
        mu = mu[sorted_idx]
        logvar = logvar[sorted_idx]
        gamma = gamma[:, sorted_idx]
        return pi, mu, logvar, gamma

    def gmm_em_estimation(self, features):
        """完整的 GMM-EM 参数估计
        EM 收敛后对结果做规范排序，确保分量顺序在 batch 间一致。
        """
        orig_dtype = features.dtype
        features = features.float()  # 强制 float32

        pi, mu, logvar = self._initialize_parameters(features)
        prev_elbo = -float('inf')

        for iteration in range(self.max_em_iters):
            gamma = self._e_step(features, pi, mu, logvar)
            pi_new, mu_new, logvar_new = self._m_step(features, gamma)
            current_elbo = self._compute_elbo(features, pi_new, mu_new, logvar_new, gamma)

            if abs(current_elbo - prev_elbo) < self.tol:
                break

            pi, mu, logvar = pi_new, mu_new, logvar_new
            prev_elbo = current_elbo

        # 使用收敛后的最终结果计算 gamma
        gamma = self._e_step(features, pi, mu, logvar)

        # 【改进点3】规范排序，防止标签切换
        pi, mu, logvar, gamma = self._canonical_sort(pi, mu, logvar, gamma)

        # return pi, mu, logvar, gamma
        return pi.to(orig_dtype), mu.to(orig_dtype), logvar.to(orig_dtype), gamma.to(orig_dtype)

    # ==================== Sinkhorn 软最优传输 ====================

    def _compute_cost_matrix(self, mu_img, logvar_img, mu_txt, logvar_txt):
        """构建 K×K 代价矩阵，C[i,j] = W₂²(img_i, txt_j)

        【改进点5】向量化实现，去掉双重 for 循环。
        利用广播：[K,1,D] ⊖ [1,K,D] → [K,K,D] → sum(D) → [K,K]

        W₂² 的 trace 项等价变换：
          Σ_d(σ_{i,d} + σ_{j,d} - 2√(σ_{i,d}·σ_{j,d}))
        = Σ_d(√σ_{i,d} - √σ_{j,d})²
        """
        var_img = torch.exp(logvar_img)  # [K, D]
        var_txt = torch.exp(logvar_txt)  # [K, D]

        # 均值差: ||μ_i - μ_j||²  →  [K,K]
        mean_diff = (mu_img.unsqueeze(1) - mu_txt.unsqueeze(0)).pow(2).sum(dim=-1)

        # Trace 项: Σ_d(√σ_{i,d} - √σ_{j,d})²  →  [K,K]
        std_img = torch.sqrt(var_img + 1e-8)  # [K, D]
        std_txt = torch.sqrt(var_txt + 1e-8)  # [K, D]
        trace_term = (std_img.unsqueeze(1) - std_txt.unsqueeze(0)).pow(2).sum(dim=-1)

        return mean_diff + trace_term

    def _sinkhorn_coupling(self, mu_img, logvar_img, mu_txt, logvar_txt,
                            pi_img, pi_txt):
        """Sinkhorn 算法求解软最优传输耦合
        使用真实 pi 作为边际分布。
        epsilon 直接使用学习值（极小 epsilon 使耦合接近 one-hot）。
        """
        orig_dtype = mu_img.dtype
        mu_img = mu_img.float()
        logvar_img = logvar_img.float()
        mu_txt = mu_txt.float()
        logvar_txt = logvar_txt.float()
        pi_img = pi_img.float()
        pi_txt = pi_txt.float()

        K = mu_img.shape[0]
        device = mu_img.device
        epsilon = self.sinkhorn_epsilon

        # 构建代价矩阵并归一化
        C = self._compute_cost_matrix(mu_img, logvar_img, mu_txt, logvar_txt)
        C_scale = C.max().clamp(min=1e-3)
        C_normalized = C / C_scale

        # Gibbs 核的对数
        log_K = -C_normalized / epsilon

        # 使用真实 pi 作为边际分布（对数空间）
        log_a = torch.log(pi_img + 1e-10)
        log_b = torch.log(pi_txt + 1e-10)

        # 对偶变量初始化
        f = torch.zeros(K, device=device)
        g = torch.zeros(K, device=device)

        # Sinkhorn 迭代
        for _ in range(self.sinkhorn_iters):
            f = log_a - torch.logsumexp(log_K + g.unsqueeze(0), dim=1)
            g = log_b - torch.logsumexp(log_K + f.unsqueeze(1), dim=0)

        # 计算软耦合
        log_T = f.unsqueeze(1) + log_K + g.unsqueeze(0)
        T = torch.exp(log_T)

        # return T
        return T.to(orig_dtype)

    # ==================== 互补性正则化 ====================

    def _complementarity_loss(self, mu, logvar, delta=1.0):
        """互补性正则化损失：鼓励同一模态内不同分量捕获不同的语义信息"""
        K, D = mu.shape

        # 1. 正交性约束
        ortho_loss = 0.0
        count = 0
        for i in range(K):
            for j in range(i + 1, K):
                cos_sim = F.cosine_similarity(mu[i].unsqueeze(0), mu[j].unsqueeze(0), dim=1)
                ortho_loss += cos_sim.pow(2).squeeze()
                count += 1
        ortho_loss = ortho_loss / count if count > 0 else torch.tensor(0.0, device=mu.device)

        # 2. 最小 KL 分离
        sep_loss = torch.tensor(0.0, device=mu.device)
        for i in range(K):
            for j in range(i + 1, K):
                var_i = torch.exp(logvar[i])
                var_j = torch.exp(logvar[j])

                kl_ij = 0.5 * (torch.sum(logvar[j] - logvar[i]) +
                               torch.sum(var_i / var_j) +
                               torch.sum((mu[i] - mu[j]).pow(2) / var_j) - D)
                kl_ji = 0.5 * (torch.sum(logvar[i] - logvar[j]) +
                               torch.sum(var_j / var_i) +
                               torch.sum((mu[j] - mu[i]).pow(2) / var_i) - D)

                sym_kl = (kl_ij + kl_ji) / 2
                sep_loss = sep_loss + F.relu(delta - sym_kl)

        sep_loss = sep_loss / count if count > 0 else torch.tensor(0.0, device=mu.device)

        return self.orthogonality_weight * ortho_loss + self.separation_weight * sep_loss

    # ==================== 不确定性感知加权重建 ====================

    def _uncertainty_aware_reconstruction(self, original_features, aligned_features_per_comp,
                                           gamma, mu, logvar):
        """不确定性感知加权重建"""
        B, D = original_features.shape
        K = gamma.shape[1]

        precision_per_comp = 1.0 / (torch.exp(logvar) + 1e-8)
        avg_precision = precision_per_comp.mean(dim=1)

        weights = gamma * avg_precision.unsqueeze(0)
        weights = weights / (weights.sum(dim=1, keepdim=True) + 1e-10)

        fused_aligned = torch.zeros(B, D, device=original_features.device)
        for k in range(K):
            w_k = weights[:, k].unsqueeze(1)
            fused_aligned = fused_aligned + w_k * aligned_features_per_comp[k]

        gate = torch.sigmoid(self.reconstruct_gate)
        reconstructed = gate * original_features + (1 - gate) * fused_aligned

        enhanced = self.feature_enhancer(reconstructed)
        return enhanced

    # ==================== Forward ====================

    def forward(self, image_feats, text_feats, return_gmm_params=False):
        """前向传播：Per-batch GMM-EM + Sinkhorn软匹配校准

        流程：
        Step 1: Per-batch GMM-EM 参数估计 + 规范排序
        Step 2: Sinkhorn 软耦合（极小 epsilon 使耦合接近硬匹配）
        Step 3: 软目标逐分量对齐
        Step 4: 互补性正则化
        Step 5: 不确定性感知加权重建
        Step 6: 组合总损失 + 梯度裁剪
        """
        B, D = image_feats.shape
        K = self.num_components

        # ===== Step 1: Per-batch GMM-EM 参数估计 + 规范排序 =====
        pi_img, mu_img, logvar_img, gamma_img = self.gmm_em_estimation(image_feats)
        pi_txt, mu_txt, logvar_txt, gamma_txt = self.gmm_em_estimation(text_feats)

        # ===== Step 2: Sinkhorn 软耦合 =====
        T = self._sinkhorn_coupling(
            mu_img, logvar_img,
            mu_txt, logvar_txt,
            pi_img, pi_txt
        )  # [K, K]

        # 行归一化
        T_row = T / (T.sum(dim=1, keepdim=True) + 1e-10)  # [K, K]

        # ===== Step 3: 软目标逐分量对齐 =====
        aligned_img_per_comp = []
        aligned_txt_per_comp = []
        total_align_loss = 0.0

        for k in range(K):
            # 软文本目标：T_row[k] 加权组合所有文本分量
            soft_mu_txt_k = T_row[k] @ mu_txt
            soft_logvar_txt_k = T_row[k] @ logvar_txt

            # 扩展到 batch 维度
            mu_img_k = mu_img[k].unsqueeze(0).expand(B, -1)
            logvar_img_k = logvar_img[k].unsqueeze(0).expand(B, -1)
            soft_mu_txt_k_exp = soft_mu_txt_k.unsqueeze(0).expand(B, -1)
            soft_logvar_txt_k_exp = soft_logvar_txt_k.unsqueeze(0).expand(B, -1)

            aligned_img_k, aligned_txt_k, loss_k = self.component_aligners[k](
                mu_img_k, soft_mu_txt_k_exp, logvar_img_k, soft_logvar_txt_k_exp
            )

            aligned_img_per_comp.append(aligned_img_k)
            aligned_txt_per_comp.append(aligned_txt_k)
            total_align_loss += loss_k

        total_align_loss /= K

        # ===== Step 4: 互补性正则化 =====
        comp_loss_img = self._complementarity_loss(mu_img, logvar_img, delta=self.delta_img)
        comp_loss_txt = self._complementarity_loss(mu_txt, logvar_txt, delta=self.delta_txt)
        complementarity_loss = comp_loss_img + comp_loss_txt

        # ===== Step 5: 不确定性感知加权重建 =====
        aligned_img = self._uncertainty_aware_reconstruction(
            image_feats, aligned_img_per_comp, gamma_img,
            mu_img, logvar_img
        )

        aligned_txt = self._uncertainty_aware_reconstruction(
            text_feats, aligned_txt_per_comp, gamma_txt,
            mu_txt, logvar_txt
        )

        # ===== Step 6: 组合总损失 + 梯度裁剪 =====
        align_loss = total_align_loss + complementarity_loss

        if return_gmm_params:
            gmm_params = {
                'mu_img': mu_img,
                'logvar_img': logvar_img,
                'gamma_img': gamma_img,
                'mu_txt': mu_txt,
                'logvar_txt': logvar_txt,
                'gamma_txt': gamma_txt,
                'soft_coupling': T,
                'sinkhorn_epsilon': self.sinkhorn_epsilon,
            }
            return aligned_img, aligned_txt, align_loss, gmm_params

        return aligned_img, aligned_txt, align_loss



class CrossModalDistributionAligner(nn.Module):
    """修正版：跨模态分布对齐网络"""
    def __init__(self, embed_dim):
        super().__init__()
        self.embed_dim = embed_dim

        # 分布变换网络
        self.distribution_proj = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.BatchNorm1d(embed_dim),
            nn.ReLU(),
            nn.Dropout(p=0.1),
            nn.Linear(embed_dim, embed_dim),
        )

        # 互信息估计器
        self.mi_estimator = MutualInformationEstimator(embed_dim)

        self.init_weights()

    def init_weights(self):
        for m in self.children():
            if isinstance(m, nn.Linear):
                r = np.sqrt(6.) / np.sqrt(m.in_features + m.out_features)
                m.weight.data.uniform_(-r, r)
                m.bias.data.fill_(0)
            elif isinstance(m, nn.BatchNorm1d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

    def wasserstein_distance(self, mu1, mu2, logvar1, logvar2):
        """计算两个高斯分布之间的Wasserstein距离"""
        var1 = torch.exp(logvar1)
        var2 = torch.exp(logvar2)

        # W2^2 = ||μ1 - μ2||^2 + tr(Σ1 + Σ2 - 2(Σ1Σ2)^{1/2})
        mean_diff = torch.norm(mu1 - mu2, p=2, dim=-1).pow(2)

        # 对于对角协方差，简化计算
        trace_term = torch.sum(var1 + var2 - 2 * torch.sqrt(var1 * var2), dim=-1)

        return mean_diff + trace_term

    def forward(self, mu_img, mu_txt, logvar_img, logvar_txt):
        """分布对齐前向传播"""
        B, D = mu_img.shape

        # 1. 计算Wasserstein距离作为对齐损失
        w_dist = self.wasserstein_distance(mu_img, mu_txt, logvar_img, logvar_txt)

        # 2. 互信息最大化
        mi_loss = self.mi_estimator.info_nce_loss(mu_img, mu_txt)

        # 3. 分布投影对齐
        aligned_img = self.distribution_proj(mu_img)
        aligned_txt = self.distribution_proj(mu_txt)

        # 4. 组合损失
        # total_align_loss = 0.7 * w_dist.mean() + 0.3 * mi_loss
        total_align_loss = w_dist.mean() + mi_loss

        return aligned_img, aligned_txt, total_align_loss


class GaussianPromptCrossPurifier(nn.Module):
    """
    高斯引导的跨模态提示净化与动态Token重组
    包含：软分配、正确切分提示、移除输出温度缩放
    [旧模块，保留供参考，已替换为DCPTR]
    """
    def __init__(self, embed_dim, num_prompts=4, num_layers=2, num_heads=8,
                 keep_ratio=0.6, dropout=0.1, max_txt_len=248):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_prompts = num_prompts
        self.keep_ratio = keep_ratio

        # 1. 提示生成器
        self.prompt_gen_img = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 2, embed_dim * num_prompts)
        )
        self.prompt_gen_txt = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 2, embed_dim * num_prompts)
        )

        # 2. 方差引导的不确定性门控
        self.uncertainty_gate = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 4),
            nn.ReLU(),
            nn.Linear(embed_dim // 4, 1),
            nn.Sigmoid()
        )

        # 3. 双流净化层
        self.purify_layers = nn.ModuleList([
            GCPBlock(embed_dim, num_heads, dropout=0.0)
            for _ in range(num_layers)
        ])

        # 4. 重要性评分器
        self.importance_scorer = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.ReLU(),
            nn.Linear(embed_dim // 2, 1)
        )

        # 6. 位置编码
        self.pos_embed_img = nn.Parameter(torch.randn(1, 32, embed_dim) * 0.01)
        self.pos_embed_txt = nn.Parameter(torch.randn(1, max_txt_len, embed_dim) * 0.01)

        # 手动对提示生成器的最后一层进行小初始化
        self._small_init_last_layer(self.prompt_gen_img)
        self._small_init_last_layer(self.prompt_gen_txt)
        self._small_init_last_layer(self.uncertainty_gate, scale=0.01)
        self._small_init_last_layer(self.importance_scorer, scale=0.01)

    def _small_init_last_layer(self, module, scale=0.01):
        """将 Sequential 的最后一层 Linear 权重初始化为 scale * 标准正态分布"""
        if isinstance(module, nn.Sequential):
            last_layer = module[-1]
            if isinstance(last_layer, nn.Linear):
                nn.init.normal_(last_layer.weight, mean=0.0, std=scale)
                nn.init.zeros_(last_layer.bias)

    def init_weights(self):
        for m in self.children():
            if isinstance(m, nn.Linear):
                r = np.sqrt(6.) / np.sqrt(m.in_features + m.out_features)
                m.weight.data.uniform_(-r, r)
                m.bias.data.fill_(0)
            elif isinstance(m, nn.BatchNorm1d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

    def forward(self, local_feats, local_text, global_feat_cal, global_text_cal,
                mu_img=None, logvar_img=None, mu_txt=None, logvar_txt=None):
        """
        [旧模块，保留供参考，已替换为DCPTR]
        输入:
            local_feats: [B, N_img, D]  原始图像局部token (N_img=32)
            local_text: [B, M, D]       原始文本token (M=248)
            global_feat_cal: [B, D]     DCM校准后的图像全局特征
            global_text_cal: [B, D]     DCM校准后的文本全局特征
            mu_img, logvar_img: [B, D]  (可选)GMM选出的图像分量均值/对数方差
            mu_txt, logvar_txt: [B, D]  (可选)文本分量均值/对数方差
        输出:
            purified_vis: [B, N_keep, D]  净化且精简后的图像token
            purified_txt: [B, M, D]       净化后的文本token
            aux_losses: dict              辅助损失项
        """
        B, N_img, D = local_feats.shape
        M = local_text.shape[1]

        # === 生成提示向量 ===
        prompt_img = self.prompt_gen_img(global_feat_cal).view(B, self.num_prompts, D)

        # === 计算不确定性门控值 ===
        if logvar_img is not None:
            var_img = torch.exp(torch.clamp(logvar_img, min=-10, max=10))  # 裁剪
            gate_img = self.uncertainty_gate(var_img)
        else:
            gate_img = torch.ones(B, 1, device=local_feats.device) * 0.1
        if logvar_txt is not None:
            var_txt = torch.exp(torch.clamp(logvar_txt, min=-10, max=10))
            gate_txt = self.uncertainty_gate(var_txt)
        else:
            gate_txt = torch.ones(B, 1, device=local_text.device) * 0.1

        # === 多层净化交互 ===
        entropy_loss = 0.0
        img_tokens = local_feats
        txt_tokens = local_text

        # === 精简图像 token：基于 Gumbel‑Softmax 的可微分组（软分配，不丢弃任何token） ===
        importance_scores = self.importance_scorer(img_tokens).squeeze(-1)  # [B, N_img]
        final_scores = importance_scores

        keep_num = max(8, int(N_img * self.keep_ratio))

        logits_base = torch.zeros(B, N_img, keep_num + 1, device=img_tokens.device)
        logits_base[:, :, :keep_num] = final_scores.unsqueeze(-1) * 0.5

        tau = 1.0
        assign = F.gumbel_softmax(logits_base, tau=tau, hard=False, dim=-1)  # [B, N, K+1]
        assign_keep = assign[:, :, :keep_num]  # [B, N, K]
        purified_vis = torch.einsum('b n k, b n d -> b k d', assign_keep, img_tokens)

        # 文本token不精简
        purified_txt = txt_tokens

        # === 辅助损失 ===
        aux_losses = {
            'entropy_loss': entropy_loss / len(self.purify_layers),
            'cover_loss': self._compute_mmd_loss(local_feats, purified_vis)
        }

        return purified_vis, purified_txt, aux_losses

    def _compute_mmd_loss(self, original, selected):
        """最大均值差异损失，约束精简前后分布一致"""
        B, N1, D = original.shape
        N2 = selected.shape[1]
        original_flat = original.reshape(B * N1, D)
        selected_flat = selected.reshape(B * N2, D)

        def gaussian_kernel(x, y, kernel_mul=2.0, kernel_num=5):
            L2 = torch.cdist(x, y, p=2) ** 2
            bandwidths = kernel_mul ** torch.arange(kernel_num, device=x.device)
            K = 0
            for bw in bandwidths:
                K += torch.exp(-L2 / bw)
            return K / kernel_num

        xx = gaussian_kernel(original_flat, original_flat)
        yy = gaussian_kernel(selected_flat, selected_flat)
        xy = gaussian_kernel(original_flat, selected_flat)
        mmd = xx.mean() + yy.mean() - 2 * xy.mean()
        return mmd


class GCPBlock(nn.Module):
    """高斯引导的跨模态提示交互块（修复num_prompts错误和温度缩放）
    [旧模块，保留供参考]
    """
    def __init__(self, dim, num_heads, dropout):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        # 图像侧
        self.norm_img1 = nn.LayerNorm(dim)
        self.self_attn_img = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm_img2 = nn.LayerNorm(dim)
        self.cross_attn_img = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm_img3 = nn.LayerNorm(dim)
        self.ffn_img = nn.Sequential(
            nn.Linear(dim, dim * 4), nn.ReLU(), nn.Dropout(dropout), nn.Linear(dim * 4, dim)
        )
        # 文本侧
        self.norm_txt1 = nn.LayerNorm(dim)
        self.self_attn_txt = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)

        self.alpha_self_img = nn.Parameter(torch.tensor(0.1))
        self.alpha_self_txt = nn.Parameter(torch.tensor(0.1))

        self.gcp_self_t = nn.Linear(dim, dim)
        self.relu = nn.ReLU()
        self.gcp_self_v = nn.Linear(dim, dim)

        self.init_weights()

    def init_weights(self):
        for attn in [self.self_attn_img, self.self_attn_txt, self.cross_attn_img,]:
            nn.init.xavier_uniform_(attn.in_proj_weight, gain=0.1)
            if attn.in_proj_bias is not None:
                nn.init.zeros_(attn.in_proj_bias)
            nn.init.xavier_uniform_(attn.out_proj.weight, gain=0.1)
            if attn.out_proj.bias is not None:
                nn.init.zeros_(attn.out_proj.bias)

        for m in self.children():
            if isinstance(m, nn.Linear):
                r = np.sqrt(6.) / np.sqrt(m.in_features + m.out_features)
                m.weight.data.uniform_(-r, r)
                m.bias.data.fill_(0)
            elif isinstance(m, nn.BatchNorm1d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

    def forward(self, img_tokens, txt_tokens, prompt_img, prompt_txt,
                gate_img, gate_txt):
        B = img_tokens.shape[0]

        img_tokens_out = img_tokens
        txt_tokens_out = txt_tokens

        return img_tokens_out, txt_tokens_out, 0.0

    def _entropy_loss(self, attn_weights):
        if attn_weights is None:
            return 0.0
        eps = 1e-8
        entropy = - (attn_weights * torch.log(attn_weights + eps)).sum(dim=-1).mean()
        return entropy


class UGCPLayer(nn.Module):
    """不确定性门控跨模态净化层 (UGCP的单层)

    图像token通过交叉注意力获取文本信息，用于消歧。
    包含LayerNorm + Cross-Attention + FFN + 残差连接。

    输入:
        img_tokens: [B, N_img, D]
        text_tokens: [B, M, D]
    输出:
        output: [B, N_img, D]
    """
    def __init__(self, embed_dim, num_heads, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.norm2 = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),  # 2x expansion (reduced from 4x for param efficiency)
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 2, embed_dim),
            nn.Dropout(dropout)
        )

        self._init_weights()

    def _init_weights(self):
        # 多头注意力使用xavier初始化 (与GCPBlock风格一致)
        if hasattr(self.cross_attn, 'in_proj_weight') and self.cross_attn.in_proj_weight is not None:
            nn.init.xavier_uniform_(self.cross_attn.in_proj_weight, gain=0.1)
        if hasattr(self.cross_attn, 'in_proj_bias') and self.cross_attn.in_proj_bias is not None:
            nn.init.zeros_(self.cross_attn.in_proj_bias)
        if hasattr(self.cross_attn, 'out_proj'):
            nn.init.xavier_uniform_(self.cross_attn.out_proj.weight, gain=0.1)
            nn.init.zeros_(self.cross_attn.out_proj.bias)

        for m in self.children():
            if isinstance(m, nn.Linear):
                r = np.sqrt(6.) / np.sqrt(m.in_features + m.out_features)
                m.weight.data.uniform_(-r, r)
                m.bias.data.fill_(0)
            elif isinstance(m, nn.BatchNorm1d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, img_tokens, text_tokens):
        """
        输入:
            img_tokens: [B, N_img, D]
            text_tokens: [B, M, D]
        输出:
            output: [B, N_img, D]
        """
        # 交叉注意力: image query, text key/value
        normed_img = self.norm1(img_tokens)  # [B, N_img, D]
        cross_out, _ = self.cross_attn(
            normed_img, text_tokens, text_tokens
        )  # [B, N_img, D]
        img_tokens = img_tokens + cross_out  # 残差连接

        # FFN
        normed_img = self.norm2(img_tokens)  # [B, N_img, D]
        ffn_out = self.ffn(normed_img)  # [B, N_img, D]
        img_tokens = img_tokens + ffn_out  # 残差连接

        return img_tokens


# latest_utils.py 末尾添加

def visualize_sinkhorn_coupling(T, epoch, batch_idx, save_dir="./sinkhorn_viz"):
    """
    可视化 Sinkhorn 软耦合矩阵 T
    T: [K, K] tensor, 行和 ≈ pi_img, 列和 ≈ pi_txt (方案A)
    """
    import os
    import matplotlib.pyplot as plt
    import seaborn as sns
    os.makedirs(save_dir, exist_ok=True)

    K = T.shape[0]
    T_np = T.cpu().detach().numpy()
    row_sums = T_np.sum(axis=1)
    col_sums = T_np.sum(axis=0)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # 左图：原始软耦合矩阵
    sns.heatmap(T_np, annot=True, fmt='.3f', cmap='Blues',
                xticklabels=[f'Txt_{i}' for i in range(K)],
                yticklabels=[f'Img_{i}' for i in range(K)],
                ax=axes[0], cbar_kws={'label': 'Coupling Weight'})
    axes[0].set_title(f'Sinkhorn Soft Coupling T (Epoch {epoch + 1})')
    axes[0].set_xlabel('Text Components (Target)')
    axes[0].set_ylabel('Image Components (Source)')

    # 右图：行归一化后的概率分布（看每个图像分量如何分配概率给文本分量）
    T_row_norm = T_np / (row_sums[:, np.newaxis] + 1e-8)
    sns.heatmap(T_row_norm, annot=True, fmt='.3f', cmap='Reds',
                xticklabels=[f'Txt_{i}' for i in range(K)],
                yticklabels=[f'Img_{i}' for i in range(K)],
                ax=axes[1], cbar_kws={'label': 'Row-normalized Prob'})
    axes[1].set_title(f'Row-normalized T (Img→Txt Assignment)')
    axes[1].set_xlabel('Text Components')
    axes[1].set_ylabel('Image Components')

    plt.tight_layout()

    # 打印诊断信息
    print(f"\n[Viz] Sinkhorn matrix saved to {save_dir}/sinkhorn_epoch_{epoch + 1}.png")
    print(f"[Viz] Row sums (should ≈ pi_img): {row_sums.round(4)}")
    print(f"[Viz] Col sums (should ≈ pi_txt): {col_sums.round(4)}")

    # 计算对角线硬分配占比（用于判断软硬程度）
    if K == 2:
        diag_ratio = (T_np[0, 0] + T_np[1, 1]) / T_np.sum()
        off_diag_ratio = (T_np[0, 1] + T_np[1, 0]) / T_np.sum()
        print(f"[Viz] Diagonal allocation ratio: {diag_ratio:.3f}, Off-diagonal: {off_diag_ratio:.3f}")

    plt.savefig(os.path.join(save_dir, f'sinkhorn_epoch_{epoch + 1}.png'), dpi=150)
    plt.close()

    return T_np
