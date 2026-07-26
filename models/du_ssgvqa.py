"""
Version6:

"""
import pdb
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel
from transformers import BertTokenizer, BertModel, BertConfig, BertForMaskedLM
from torchvision.ops import roi_pool, roi_align
import timm
import math
import networkx as nx
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv

class Du_SSGVQA(nn.Module):
    def __init__(self,
                 config=None,
                 ):
        super().__init__()
        self.config = config
        self.vision_encoder = ConvNeXtTinyFeatureExtractor()
        # "ConvNeXt tiny"
        # self.vision_proj = nn.Linear(768, config['model']['embed_dim'])
        "ConvNeXt large"
        self.vision_proj = nn.Linear(1536, config['model']['embed_dim'])

        "text encoder"
        # 直接使用 'bert-base-uncased' 加载模型和词表
        self.tokenizer = AutoTokenizer.from_pretrained(config['model']['Text_encoder']['pretrained'],
                                                       trust_remote_code=True)
        "训练阶段使用预训练权重"
        bert_config = BertConfig.from_pretrained(config['model']['Text_encoder']['pretrained'])
        self.text_encoder = BertModel.from_pretrained(config['model']['Text_encoder']['pretrained'],
                                                      config=bert_config)
        # 冻结文本编码器
        for param in self.text_encoder.parameters():
            param.requires_grad = False  # 冻结所有参数

        "align two multimodal"
        content_width = self.text_encoder.config.hidden_size
        self.text_proj = nn.Linear(content_width,
                                      config['model']['embed_dim'])

        # Step 1: 定义 learnable context
        if config['dataset']['name'] == 'EndoVis':
            self.object_labels = {
                0: "kidney",
                1: "bipolar forceps",
                2: "prograsp forceps",
                3: "monopolar curved scissors",
                4: "clip applier",
                5: "suction",
                6: "ultrasound probe",
                7: "large needle driver",
                8: "stapler",
                100: "none"
            }
        self.n_ctx = 4  # 可学习上下文token数量
        # 初始化可学习上下文 (共享上下文模式)
        self.ctx = nn.Parameter(torch.randn(self.n_ctx, content_width))

        # 手术器械-功能知识图谱
        features, self.tool_data = SurgicalToolGraph()
        self.model_gnn = GCN(input_dim=features.shape[1],
                        hidden_dim=256,
                        output_dim=config['model']['embed_dim'])
        self.graph_embedding = self.model_gnn(self.tool_data)

        "coord encoder"
        # self.coord_encoder = nn.Sequential(
        #     nn.Linear(4, 256),  # 4D box (x, y, w, h) → hidden_dim
        #     nn.ReLU(),
        #     nn.Linear(256, config['model']['embed_dim'])  # hidden_dim → embed_dim
        # )

        self.coord_encoder = SinusoidalBoxEncoder(num_freqs=16, embed_dim=config['model']['embed_dim'])

        # MLP网络：拼接后进行映射
        self.PriorMlp = nn.Sequential(
            nn.Linear(config['model']['embed_dim']*3, config['model']['embed_dim']),
            nn.ReLU(),
            nn.Linear(config['model']['embed_dim'], config['model']['embed_dim']),
            nn.ReLU(),
            nn.Linear(config['model']['embed_dim'], config['model']['embed_dim'])
        )

        # # self.PriorMlp = nn.Sequential(
        # #     nn.Linear(config['model']['embed_dim']*2, config['model']['embed_dim']),

        # # )

        # self.cross_attn_fusion = CrossAttentionFusion(embed_dim=config['model']['embed_dim'], num_heads=4)


        "fuse multimodal"
        self.Gated_Fusion = GatedFusionLayer(config['model']['embed_dim'],
                                             config['model']['embed_dim'],
                                             config['model']['embed_dim'])

        "adaptive fusion parameters"
        # self.top_k = config['model']['top_k']
        # self.adaptive_weights = nn.Parameter(torch.ones(self.top_k + 1))
        # # self.adaptive_weights = nn.Parameter(torch.ones(config['model']['top_k'] + 1))
        # self.adaptive_weights.requires_grad = True

        # "Multi-Stage Gated Expert Fusion"
        self.top_k = config['model']['top_k']
        # self.moe_fusion = MoEFusion(config['model']['embed_dim'],
        #                             config['model']['embed_dim'],
        #                             self.top_k)

        "DenseMoE"
        self.moe_fusion = DenseMoE(config['model']['embed_dim'],
                                   config['model']['embed_dim'],
                                   num_experts=config['model']['num_experts'],
                                   router_top_k=config['model']['num_experts']
                                   )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config['model']['embed_dim'],
            nhead=8,
            dim_feedforward=config['model']['embed_dim'] * 4,
            dropout=0.1,
            activation='relu'
        )

        self.fusion_encoder = nn.TransformerEncoder(encoder_layer=encoder_layer, num_layers=3)

        # self.answer_classifier = nn.Sequential(nn.Linear(config['model']['embed_dim'],
        #                                                  config['model']['num_class']))
        "使用ReLUctant激活函数"
        self.answer_classifier = nn.Sequential(
            nn.Linear(config['model']['embed_dim'], 256),
            nn.ReLU(),  # ReLU 激活函数
            nn.Linear(256, config['model']['num_class'])
        )

        self.fn = nn.CrossEntropyLoss()
        # 定义 Focal Loss
        # self.fn = FocalLoss(alpha=0.5, gamma=2)

    def forward(self, global_feat, local_feat, image, question, label, local_box, detect_label, is_train=True):

        global_embeddings, local_embeddings = self.vision_encoder(image, local_box)
        global_feat, local_feat = global_embeddings, local_embeddings
        # pdb.set_trace()

        # question = ['How does BERT work?', 'what is the weather today?']
        # answer = ['BERT is designed based on Transformer Encoder.', 'It is snowy and clod.']
        # 使用编码器生成嵌入表示
        # # prepare questions
        # "问题文本编码"
        # questions = []
        # for q in question:
        #     questions.append(q)
        question_token = self.tokenizer(question,
                                        padding='longest',
                                        truncation=True,
                                        max_length=30,
                                        return_tensors='pt').to(label.device)
        question_encoder = self.text_encoder(question_token.input_ids,
                                             attention_mask=question_token.attention_mask,
                                             return_dict=True)
        question_encoder = self.text_proj(question_encoder.last_hidden_state)
        "==> [bz, 512]"
        CLS_feat = question_encoder[:, 0, :]

        "anchor label-文本编码"
        class_ids = [0,1,2,3,4,5,6,7,8,9,100]
        "Learnable vector + [detect label] 构成的文本特征 shape[num of set,dim]"
        label_embeddings_set = self.encode_detectlabel(class_ids)

        # Step 1: 转为 list，逐个 label 查名字
        bz, num_objects = detect_label.shape
        detect_label = detect_label.cpu().tolist()  # [[1, 2, 5, ...], [0, 4, 7, ...], ...]
        flat_labels = sum(detect_label, [])  # 扁平化

        # 将flat_labels映射到label_embeddings_set的索引
        indices = [min(l, 10) for l in flat_labels]  # 对于标签100，确保索引为10

        # Step 2: 从label_embeddings_set中检索对应的特征
        # 这里假设label_embeddings_set是一个[11, 512]的tensor
        label_embeddings_set = label_embeddings_set.to(label.device)
        object_embeddings_flat = label_embeddings_set[indices]  # shape: [bz*num_objects, 512]

        # Step 3: 重塑为[bz, num_objects, 512]
        object_embeddings = object_embeddings_flat.reshape(bz, num_objects, -1)  # shape: [bz, num_objects, 512]

        # 器械功能知识图谱编码[bz, num_objects, 512]

        tool_data = self.tool_data.to(label.device)
        graph_embedding_set = self.model_gnn(tool_data)
        graph_embeddings_flat = graph_embedding_set[indices]
        graph_embeddings = graph_embeddings_flat.reshape(bz, num_objects, -1)

        # 编码anchor坐标信息
        "anchor 坐标编码"
        coord_feat = self.coord_encoder(local_box)
        # pdb.set_trace()

        # prepare global feature, local feature
        "anchor 局部图像映射编码"
        "==> [bz, 15/10, dim]"
        local_visual_feat = self.vision_proj(local_feat)
        mask = (local_feat.sum(dim=-1, keepdim=True) == 0)  # Identify zero vectors
        local_visual_embeddings = local_visual_feat * (~mask).float()  # Ensure projected zero vectors remain zero
        coord_embeddings = coord_feat * (~mask).float()  # Ensure projected zero vectors remain zero
        object_embeddings = object_embeddings * (~mask).float()
        # graph_embeddings = graph_embeddings * (~mask).float()
        "==> [bz, dim]"
        "全局图像映射编码"
        global_visual_feat = self.vision_proj(global_feat)

        # Calculate similarity between each question and local visual features
        batch_size, num_local_regions, projection_dim = local_visual_embeddings.shape
        CLS_feats = CLS_feat.unsqueeze(1).expand(-1, num_local_regions, -1)  # [bz, num_local_regions, projection_dim]
        "anchor标签名称和问题相似度"
        "proposal region即局部图像和问题相似度"
        visual_similarity = F.cosine_similarity(CLS_feats, local_visual_embeddings, dim=-1)  # [bz, num_local_regions]
        object_similarity = F.cosine_similarity(CLS_feats, object_embeddings, dim=-1)
        # coord_similarity = F.cosine_similarity(CLS_feats, coord_embeddings, dim=-1)  # [bz, num_local_regions]
        # similarity = visual_similarity + object_similarity
        # # 将 mask 为 True 的位置赋值为 -inf，防止无效区域被选中
        # similarity[mask.squeeze(-1)] = float('-inf')

        visual_similarity[mask.squeeze(-1)] = float('-inf')
        object_similarity[mask.squeeze(-1)] = float('-inf')
        # 对 visual_similarity 和 object_similarity 使用 softmax
        visual_similarity_p = F.softmax(visual_similarity, dim=-1)  # [bz, num_local_regions]
        object_similarity_p = F.softmax(object_similarity, dim=-1)  # [bz, num_local_regions]
        similarity = visual_similarity_p + object_similarity_p


        # # Select the best matching local visual feature for each question
        # best_local_indices = torch.argmax(similarity, dim=-1)  # [bz]
        # best_local_features = local_visual_feat[torch.arange(batch_size), best_local_indices, :]  # [bz, projection_dim]

        # Select top-k matching local visual features for each question
        top_k_indices = torch.topk(similarity, k=self.top_k, dim=-1).indices  # [bz, top_k]
        best_local_features = torch.stack(
            [local_visual_embeddings[i, top_k_indices[i]] for i in range(batch_size)]
        )  # [bz, top_k, embed_dim]
        "best anchor coordinate feature"
        best_coord_features = torch.stack(
            [coord_embeddings[i, top_k_indices[i]] for i in range(batch_size)]
        )  # [bz, top_k, embed_dim]
        best_tool_features = torch.stack(
            [graph_embeddings[i, top_k_indices[i]] for i in range(batch_size)]
        )  # [bz, top_k, embed_dim]


        # local_guided_feat = best_local_features + best_coord_features + best_tool_features
        # Method2 拼接三种模态特征
        concatenated_features = torch.cat([best_local_features, best_coord_features, best_tool_features], dim=-1)
        # Method 1 拼接两种特征特征
        # concatenated_features = torch.cat([best_local_features, best_coord_features], dim=-1)
        # 将拼接后的特征输入到MLP进行处理
        local_guided_feat = self.PriorMlp(concatenated_features)

        # # Method3 最简单的方式融合三种模态特征
        # local_guided_feat = best_local_features + best_coord_features + best_tool_features

        # # Method4 以图像特征为基础使用Attention 然后相加
        # local_guided_feat = self.cross_attn_fusion(
        #                     I=best_local_features,
        #                     C=best_coord_features,
        #                     P=best_tool_features
        #                 )  # [bz, top_k, embed_dim]


        # pdb.set_trace()
        global_guided_feat = global_visual_feat.unsqueeze(1)
        # pdb.set_trace()
        # "Fusion Method0: 门控机制 + 自适应参数"
        """

        (1) 图像全局特征、top-k个局部特征分别与文本特征进行门控机制融合==>f0,f1,f2,f3...
        (2)f0,f1,f2,f3利用自适应权重参数进行融合==> fused feat[bz,dim]

        # f0 = self.Gated_Fusion(CLS_feat, global_guided_feat.squeeze(1))
        # local_guided_feats = [self.Gated_Fusion(CLS_feat, local_guided_feat[:, i, :]) for i in range(self.top_k)]
        # "消融: w/o 语言引导机制"
        # # f0 = self.Gated_Fusion(CLS_feat, global_visual_feat.squeeze(1))
        # # local_guided_feats = [self.Gated_Fusion(CLS_feat, best_local_features[:, i, :]) for i in range(self.top_k)]
        # adaptive_weights = F.softmax(self.adaptive_weights, dim=0)
        # fused_feat = adaptive_weights[0] * f0
        # for i in range(self.top_k):
        #     fused_feat += adaptive_weights[i + 1] * local_guided_feats[i]
        # pdb.set_trace()
        """

        "Fusion Method3: Multi-Stage Gated Expert Fusion"
        """
        (1) 图像全局特征、top-k个局部特征分别与文本特征进行门控机制融合==>f0,f1,f2,f3...[bz,topk+1,dim]
        (2)f0,f1,f2,f3...经过MoE再次融合==> fused feat[bz,dim]
        
        # "==>f0 [bz,dim]  local_guided_feats (list) len=topk"
        # f0 = self.Gated_Fusion(CLS_feat, global_guided_feat.squeeze(1))
        # local_guided_feats = [self.Gated_Fusion(CLS_feat, local_guided_feat[:, i, :]) for i in range(self.top_k)]
        # "==> [bz, top_k+1, dim]"
        # local_guided_feats = torch.stack(local_guided_feats, dim=1)
        # "全局特征参与MoE"
        # # initial_fused_feats = torch.cat([f0.unsqueeze(1), local_guided_feats], dim=1)
        # # fused_feat = self.moe_fusion(initial_fused_feats)
        # # pdb.set_trace()
        # "全局特征不参与MoE"
        # fused_feat = self.moe_fusion(local_guided_feats) + f0
        # # pdb.set_trace()
        """

        "Fusion Method4: Multi-Stage Gated Expert Fusion"
        """
        (1) 图像全局特征、top-k个局部特征分别与文本特征进行门控机制融合==>f0,f1,f2,f3...[bz,topk+1,dim]
        (2)f1,f2,f3...fk经过MoE再次融合==> fused feat[bz,topk,dim]
        (3)f1,f2,f3...fk分别与f0相加
        (4)最终特征融合:将上述k个融合特征过N层Encoder,最终将[CLS]过MLP预测答案
        """
        "==>f0 [bz,dim]  local_guided_feats (list) len=topk"
        f0 = self.Gated_Fusion(CLS_feat, global_guided_feat.squeeze(1))
        local_guided_feats = [self.Gated_Fusion(CLS_feat, local_guided_feat[:, i, :]) for i in range(self.top_k)]   #list
        # 步骤(2): 局部特征经MoE模块融合
        # 将局部特征堆叠成一个张量用于Dense MoE的输入
        local_feats_tensor = torch.stack(local_guided_feats, dim=1)  # [bz, top_k, dim]

        fused_feature = [self.moe_fusion(local_feats_tensor[:, i, :]) for i in range(self.top_k)]   #list
        "==> [bz, top_k+1, dim]"
        "全局特征与MoE结果相加"
        # fused_feature_tensor = torch.stack(fused_feature, dim=1) + f0.unsqueeze(1)
        "全局特征不与MoE结果相加"
        fused_feature_tensor = torch.stack(fused_feature, dim=1)
        # pdb.set_trace()

        fused_feat = self.fusion_encoder( torch.cat([f0.unsqueeze(1), fused_feature_tensor], dim=1))[:, 0, :]  # [bz, dim]
        # fused_feat = self.fusion_encoder( torch.cat([f0.unsqueeze(1), fused_feature_tensor], dim=1))

        # # fused_feat = self.fusion_encoder( torch.cat([f0.unsqueeze(1), local_feats_tensor], dim=1))[:, 0, :]  # [bz, dim]
        # pdb.set_trace()

        logits = self.answer_classifier(fused_feat)

        if is_train:
            # pdb.set_trace()
            focal_loss = self.fn(logits, label)
            contrastive_loss = compute_contrastive_loss(local_visual_embeddings, object_embeddings)
            loss = focal_loss + contrastive_loss
            return loss
        else:
            return logits

    def build_prompts(self, class_ids):
            """构建CoOp提示文本"""
            prompts = []
            for cid in class_ids:
                # 安全获取类别名称，未知类别标记为"unknown_class_[id]"
                name = self.object_labels.get(cid, f"unknown_class_{cid}")

                # 使用range生成可学习上下文占位符
                ctx_placeholders = " ".join([f"[CTX{i}]" for i in range(self.n_ctx)])

                # 构建完整提示（上下文+类别名）
                prompts.append(f"{ctx_placeholders} {name}")

            return prompts

    def encode_detectlabel(self, class_ids):
        """使用CoOp编码文本"""
        # 1. 构建提示文本
        prompts = self.build_prompts(class_ids)
        tokenized = self.tokenizer(prompts, return_tensors='pt', padding=True).to(self.ctx.device)

        # 2. 获取token嵌入 (冻结的BERT嵌入)
        inputs_embeds = self.text_encoder.embeddings.word_embeddings(tokenized.input_ids)

        # 3. 替换[CTX*]占位符为可学习上下文
        for i, prompt in enumerate(prompts):
            for j in range(self.n_ctx):
                ctx_token = f"[CTX{j}]"
                if ctx_token in prompt:
                    # 找到token位置 (考虑CLS token和空格)
                    pos = prompt.split().index(ctx_token) + 1  # +1 for [CLS]
                    inputs_embeds[i, pos] = self.ctx[j]

        # 4. 通过BERT编码器
        outputs = self.text_encoder(
            inputs_embeds=inputs_embeds,
            attention_mask=tokenized.attention_mask
        )

        # 5. 获取[CLS] token作为文本特征
        text_features = outputs.last_hidden_state[:, 0, :]

        # 6. 投影到公共嵌入空间
        return self.text_proj(text_features)

def compute_contrastive_loss(local_visual_embeddings, object_embeddings, temperature=0.07):
    """
    计算图文对比损失

    参数:
        local_visual_embeddings: [batch_size, num_regions, dim] 局部视觉特征
        object_embeddings: [batch_size, num_regions, dim] 物体特征
        temperature: 温度参数，控制softmax的尖锐程度

    返回:
        对比损失值
    """
    batch_size, num_regions, dim = local_visual_embeddings.shape

    # 归一化特征
    local_visual_embeddings = F.normalize(local_visual_embeddings, p=2, dim=-1)
    object_embeddings = F.normalize(object_embeddings, p=2, dim=-1)

    # 创建mask，非零特征的位置为1
    visual_mask = (local_visual_embeddings.sum(dim=-1) != 0).float()  # [batch_size, num_regions]
    object_mask = (object_embeddings.sum(dim=-1) != 0).float()  # [batch_size, num_regions]
    valid_mask = visual_mask * object_mask  # 两个特征都有效的区域 ...由anchor带出来的信息visual_mask和object_mask一定是一致的

    total_loss = 0.0
    valid_pairs = 0
    # pdb.set_trace()

    # 遍历每个区域
    for i in range(num_regions):
        # 当前区域的正样本对
        visual_feat_i = local_visual_embeddings[:, i, :]  # [batch_size, dim]
        object_feat_i = object_embeddings[:, i, :]  # [batch_size, dim]

        # 检查哪些样本对是有效的
        valid_i = valid_mask[:, i]  # [batch_size]

        if valid_i.sum() == 0:
            continue  # 没有有效的样本对

        valid_pairs += 1

        # 计算正样本对的相似度
        pos_sim = torch.sum(visual_feat_i * object_feat_i, dim=-1)  # [batch_size]
        pos_sim = pos_sim / temperature

        # 计算负样本对的相似度
        neg_sim_list = []
        for j in range(num_regions):
            if i == j:
                continue

            visual_feat_j = local_visual_embeddings[:, j, :]  # [batch_size, dim]
            object_feat_j = object_embeddings[:, j, :]  # [batch_size, dim]

            # 计算跨模态负样本对
            neg_sim_visual_object = torch.sum(visual_feat_i * object_feat_j, dim=-1)  # [batch_size]
            neg_sim_object_visual = torch.sum(object_feat_i * visual_feat_j, dim=-1)  # [batch_size]

            # 只考虑有效的负样本对
            valid_j = valid_mask[:, j]
            valid_neg = valid_i * valid_j

            neg_sim_visual_object = neg_sim_visual_object * valid_neg
            neg_sim_object_visual = neg_sim_object_visual * valid_neg

            neg_sim_list.extend([neg_sim_visual_object, neg_sim_object_visual])


        # 合并所有相似度 19:[pos, i2t * 9(neg), t2i * 9(neg)] 这里已经剔除无效组
        all_sim = torch.cat([pos_sim.unsqueeze(1)] + [s.unsqueeze(1) for s in neg_sim_list], dim=1)

        # 计算对比损失
        labels = torch.zeros(batch_size, dtype=torch.long, device=local_visual_embeddings.device)
        loss = F.cross_entropy(all_sim, labels, reduction='none')

        # 只对有效样本计算损失
        loss = loss * valid_i
        total_loss += loss.sum()
        # print(i)
        # print(valid_i)
        # pdb.set_trace()

    if valid_pairs == 0:
        return torch.tensor(0.0, device=local_visual_embeddings.device)

    return total_loss / (valid_pairs * batch_size)

def SurgicalToolGraph():
    # 数据：手术器械与其状态的频数
    data = {
        'Idle':                [574, 252, 561, 16, 41, 69, 42, 86],
        'Grasping':            [48, 11, 0, 0, 0, 0, 0, 0],
        'Retraction':          [363, 15, 2, 0, 0, 0, 0, 0],
        'Tissue Manipulation': [211, 388, 34, 0, 53, 0, 15, 6],
        'Tool Manipulation':   [48, 70, 0, 0, 0, 0, 10, 0],
        'Cutting':             [0, 0, 482, 0, 0, 0, 0, 0],
        'Cauterization':       [0, 0, 13, 0, 0, 0, 0, 0],
        'Suction':             [0, 0, 0, 0, 60, 0, 0, 0],
        'Looping':             [76, 0, 0, 0, 0, 0, 47, 0],
        'Suturing':            [0, 0, 0, 0, 0, 0, 6, 0],
        'Staple':              [0, 0, 0, 0, 0, 0, 0, 13],
        'Ultrasound Sensing':  [0, 0, 0, 0, 0, 72, 0, 0],
        'Clipping':            [0, 15, 0, 0, 0, 0, 0, 26]
    }

    # 手术器械
    instruments = ['bipolar_forceps', 
                   'prograsps_forceps', 
                   'monopolar_curved_scissors', 
                   'clip_applier',
                   'suction', 
                   'ultrasound_probe', 
                   'large_needle_driver', 
                   'stapler']

    # 将数据转化为 DataFrame
    df = pd.DataFrame(data, index=instruments)
    # 计算每一行的总和
    row_sums = df.sum(axis=1)

    # 将频数转换为频率
    df_frequency = df.div(row_sums, axis=0)
    # 1. 构建知识图谱
    G = nx.Graph()

    # 添加节点 - 手术器械
    for instrument in instruments:
        G.add_node(instrument, type='instrument')

    # 添加节点 - 状态
    states = df.columns.tolist()
    for state in states:
        G.add_node(state, type='state')

    # 添加边 - 基于频率
    threshold = 0  # 只保留频率大于0.1的边
    for instrument in instruments:
        for state in states:
            freq = df_frequency.loc[instrument, state]
            if freq > threshold:
                G.add_edge(instrument, state, weight=freq)
    # 2. 准备GCN数据
    # 创建节点特征矩阵
    nodes = list(G.nodes)
    num_nodes = len(nodes)
    node_types = [G.nodes[n]['type'] for n in nodes]

    # 为每种节点类型创建独热编码
    unique_types = list(set(node_types))
    type_to_idx = {t: i for i, t in enumerate(unique_types)}

    # 节点特征：类型编码 + 频率特征（如果可用）
    features = []
    for node in nodes:
        # 类型特征 (one-hot)
        type_feature = [0] * len(unique_types)
        type_feature[type_to_idx[G.nodes[node]['type']]] = 1

        # 如果是器械节点，添加其所有状态的频率
        if G.nodes[node]['type'] == 'instrument':
            freq_features = df_frequency.loc[node].tolist()
        else:
            # 状态节点没有频率特征，用零填充
            freq_features = [0] * len(states)

        # 合并特征
        combined_feature = type_feature + freq_features
        features.append(combined_feature)

    features = torch.FloatTensor(features)

    # 创建边索引 (PyG格式)
    edge_index = []
    for edge in G.edges:
        u = nodes.index(edge[0])
        v = nodes.index(edge[1])
        edge_index.append([u, v])
        edge_index.append([v, u])  # 无向图需要双向边

    edge_index = torch.LongTensor(edge_index).t().contiguous()

    # 创建PyG数据对象
    data = Data(x=features, edge_index=edge_index)

    return features, data


# 3. 定义GCN模型
class GCN(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(GCN, self).__init__()
        self.conv1 = GCNConv(input_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, output_dim)

    def forward(self, data):
        x, edge_index = data.x, data.edge_index

        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, training=self.training)
        x = self.conv2(x, edge_index)

        return F.log_softmax(x, dim=1)


class SinusoidalBoxEncoder(nn.Module):
    def __init__(self, num_freqs=16, embed_dim=512):  # num_freqs = 每个坐标维度展开成多少维
        super().__init__()
        self.num_freqs = num_freqs
        self.embed_dim = embed_dim
        self.freq_bands = 1000 ** (torch.arange(0, num_freqs, dtype=torch.float32) / num_freqs)
        self.proj = nn.Linear(4 * num_freqs * 2, embed_dim)  # 4个坐标维度 × 每个维度 freq × (sin+cos)

    def forward(self, box):  # box: [B, N, 4]  (x, y, w, h)
        """
        box: Tensor [B, N, 4]  with values normalized in [0, 1]
        return: Tensor [B, N, embed_dim]
        """
        # box: [B, N, 4, 1]
        box = box.unsqueeze(-1)  # → [B, N, 4, 1]
        freqs = self.freq_bands.to(box.device)  # [num_freqs]

        # [B, N, 4, num_freqs]
        angles = box / freqs  # broadcasting

        # 正余弦编码
        sin = torch.sin(angles)
        cos = torch.cos(angles)

        # concat: [B, N, 4, 2*num_freqs]
        pos_embed = torch.cat([sin, cos], dim=-1)

        # flatten: [B, N, 4*2*num_freqs]
        pos_embed = pos_embed.view(box.shape[0], box.shape[1], -1)

        # project to embed_dim
        return self.proj(pos_embed)  # [B, N, embed_dim]

class CrossAttentionFusion(nn.Module):
    def __init__(self, embed_dim, num_heads=4):
        super().__init__()
        self.attn_coord = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, batch_first=True)
        self.attn_tool = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, batch_first=True)
    
    def forward(self, I, C, P):
        # I, C, P: [bz, top_k, embed_dim]
        # Use image as query, coord and prior as keys/values
        C_attn, _ = self.attn_coord(query=I, key=C, value=C)  # [bz, top_k, embed_dim]
        P_attn, _ = self.attn_tool(query=I, key=P, value=P)  # [bz, top_k, embed_dim]
        return I + C_attn + P_attn



class SparseExpert(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(SparseExpert, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, output_dim),
            nn.ReLU()
        )

    def forward(self, x):
        return self.network(x)


class MoEFusion(nn.Module):
    def __init__(self, input_dim, output_dim, top_k=2):
        super(MoEFusion, self).__init__()
        self.num_experts = top_k
        # self.num_experts = top_k + 1
        self.experts = nn.ModuleList([SparseExpert(input_dim, output_dim) for _ in range(self.num_experts)])
        self.gate = nn.Linear(input_dim, self.num_experts)  # 计算专家权重

    def forward(self, x):
        """
        输入: x [bz, top_k+1, dim]  (来自不同来源的 `top_k+1` 个特征)
        输出: [bz, dim] (融合后的特征)
        """
        # batch_size, num_inputs, feature_dim = x.shape  # num_inputs = top_k+1
        # x_reshaped = x.view(-1, feature_dim)

        # gate_scores = self.gate(x_reshaped)

        # 计算 gating 权重
        gate_scores = self.gate(x)  # [bz, top_k+1, num_experts]
        # pdb.set_trace()
        gate_scores = gate_scores.mean(dim=-1)  # 取均值 [bz, top_k+1]
        # pdb.set_trace()
        gate_weights = F.softmax(gate_scores, dim=1)  # 归一化权重 [bz, top_k+1]
        # pdb.set_trace()

        # 通过 experts 处理输入特征
        expert_outputs = [self.experts[i](x[:, i, :]) for i in range(self.num_experts)]  # 处理每个输入
        expert_outputs = torch.stack(expert_outputs, dim=1)  # [bz, top_k+1, dim]

        # 计算加权融合结果
        fused_result = torch.sum(gate_weights.unsqueeze(-1) * expert_outputs, dim=1)  # [bz, dim]

        # fused_result = fused_result.view(batch_size, num_inputs, -1)

        return fused_result


class DenseMoE(nn.Module):
    def __init__(self, input_size, hidden_size, num_experts=3, router_top_k=2):
        super(DenseMoE, self).__init__()

        # 路由器，计算每个专家的权重
        self.router = nn.Linear(input_size, num_experts)

        # 定义多个专家（FFNN）
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(input_size, hidden_size),
                nn.ReLU(),
                nn.Linear(hidden_size, input_size)
            ) for _ in range(num_experts)])


    def forward(self, x):
        # 获取路由器的输出，决定哪些专家处理输入
        router_output = self.router(x)  # 输出形状：(batch_size, num_experts)


        # 将路由器的输出应用softmax，得到专家的概率
        router_probs = torch.softmax(router_output, dim=-1)  # 形状：(batch_size, num_experts)

        # 每个专家计算输出
        expert_outputs = [expert(x) for expert in self.experts]  # 列表中每个元素：(batch_size, hidden_size)

        # 将 expert_outputs 堆叠成张量：(batch_size, num_experts, hidden_size)
        expert_outputs_stack = torch.stack(expert_outputs, dim=1)
        # 计算加权融合结果
        fused_result = torch.sum(router_probs.unsqueeze(-1) * expert_outputs_stack, dim=1)  # [bz, dim]
        # pdb.set_trace()

        return fused_result


class GatedFusionLayer(nn.Module):
    def __init__(self, size_in1, size_in2, size_out):
        super().__init__()
        self.size_in1, self.size_in2, self.size_out = size_in1, size_in2, size_out

        # 隐藏状态模态 1 的权重
        weights_hidden1 = torch.Tensor(size_out, size_in1)
        self.weights_hidden1 = nn.Parameter(weights_hidden1)

        # 隐藏状态模态 2 的权重
        weights_hidden2 = torch.Tensor(size_out, size_in2)
        self.weights_hidden2 = nn.Parameter(weights_hidden2)

        # 用于计算门控值的 sigmoid 权重
        weight_sigmoid = torch.Tensor(size_out * 2)
        self.weight_sigmoid = nn.Parameter(weight_sigmoid)

        # 使用 Kaiming 初始化方法初始化权重
        nn.init.kaiming_uniform_(self.weights_hidden1, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.weights_hidden2, a=math.sqrt(5))

        # 使用均匀分布初始化一维权重张量
        fan_in = size_out * 2
        bound = 1 / math.sqrt(fan_in)
        nn.init.uniform_(self.weight_sigmoid, -bound, bound)

        # 激活函数
        self.tanh_f = nn.Tanh()
        self.sigmoid_f = nn.Sigmoid()

    def forward(self, x1, x2):
        # 对两个模态应用 tanh 激活函数
        h1 = self.tanh_f(torch.mm(x1, self.weights_hidden1.t()))
        h2 = self.tanh_f(torch.mm(x2, self.weights_hidden2.t()))

        # 在特征维度上连接 h1 和 h2
        x = torch.cat((h1, h2), dim=1)

        # 使用 sigmoid 激活函数计算门控值 z
        z = self.sigmoid_f(torch.matmul(x, self.weight_sigmoid.t()))

        # 使用门控值融合两个模态
        fused_feat = z.view(z.size()[0], 1) * h1 + (1 - z).view(z.size()[0], 1) * h2
        return fused_feat


class FocalLoss(nn.Module):
    def __init__(self, alpha=0.5, gamma=1.5):
        """
        Focal Loss 计算公式:
        FL(p_t) = -alpha * (1 - p_t)^gamma * log(p_t)
        其中:
        - alpha 控制正负样本的重要性 (适用于类别不均衡, 典型值 0.25)
        - gamma 控制困难样本的关注度 (典型值 2)
        """
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits, targets):
        ce_loss = F.cross_entropy(logits, targets, reduction="none")  # 计算普通交叉熵
        pt = torch.exp(-ce_loss)  # 计算 p_t = exp(-CrossEntropy)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss  # 计算 Focal Loss
        return focal_loss.mean()


class ConvNeXtTinyFeatureExtractor(nn.Module):
    def __init__(self):
        super(ConvNeXtTinyFeatureExtractor, self).__init__()
        # model = timm.create_model("convnext_tiny", pretrained=True)
        # model = timm.create_model("convnext_large", pretrained=True)
        model = timm.create_model("convnext_large", pretrained=False)
        pdb.set_trace
        # # 冻结前两个stage
        # for param in model.stages[0].parameters():
        #     param.requires_grad = False
        # for param in model.stages[1].parameters():
        #     param.requires_grad = False
        # for param in model.stages[2].parameters():
        #     param.requires_grad = False
        # for param in model.stages[3].parameters():
        #     param.requires_grad = False

        self.model = nn.Sequential(*(list(model.children())[:-2]))
        # pdb.set_trace()

        "pooling layer and tanh activation"
        self.pooling_and_mapping = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),  # Adaptive average pooling to get fixed-size output
            nn.Flatten(),  # Flatten the output to shape [batch_size, hidden_dim]
            nn.Tanh(),  # Tanh activation
        )

    def forward(self, image, box):
        """
        参数:
            image: 输入图像 [batch_size, 3, 224, 224]
            box: 归一化锚框坐标 [batch_size, 10, 4] (cx, cy, w, h)
        返回:
            global_visual_feat: 全局特征 [batch_size, embed_dim]
            local_visual_feat: 局部特征 [batch_size, 10, embed_dim]
        """
        # 1. 提取图像特征
        image_output = self.model(image)  # [batch_size, C, H_feat, W_feat]
        bz, C, H_feat, W_feat = image_output.shape
        
        # 2. 处理全局特征
        image_embeds = torch.flatten(image_output, start_dim=2)  # [bz, C, H*W]
        # image_embeds = image_embeds.transpose(1, 2).contiguous()  # [bz, H*W, C]
        global_visual_feat = self.pooling_and_mapping(image_embeds)  # [bz, C]

        # 3. 处理局部特征 (ROI Pooling)
        # 3.1 将归一化坐标转换为特征图尺度下的坐标
        box = box.view(-1, 4)  # [bz*10, 4]
        
        # 创建空的目标tensor
        scaled_boxes = torch.zeros_like(box, device=image.device)
        
        # 只处理非零box
        non_zero_mask = ~(box == 0).all(dim=1)
        if non_zero_mask.any():
            # 转换坐标: (cx, cy, w, h) -> (x1, y1, x2, y2)
            cx, cy, w, h = box[non_zero_mask].unbind(-1)
            x1 = (cx - w/2) * W_feat
            y1 = (cy - h/2) * H_feat
            x2 = (cx + w/2) * W_feat
            y2 = (cy + h/2) * H_feat
            
            scaled_boxes[non_zero_mask] = torch.stack([x1, y1, x2, y2], dim=-1)
        
        # 3.2 添加batch索引 [bz*10, 5] (batch_idx, x1, y1, x2, y2)
        batch_indices = torch.arange(bz, device=image.device)
        batch_indices = batch_indices.repeat_interleave(10).unsqueeze(1)
        roi_boxes = torch.cat([batch_indices, scaled_boxes], dim=1)
        
        # 3.3 ROI Pooling
        pooled_features = roi_pool(
            image_output, 
            roi_boxes, 
            output_size=(1, 1), 
            spatial_scale=1.0
        )  # [bz*10, C, 1, 1]
        
        # 3.4 调整形状并处理零box
        local_visual_feat = pooled_features.view(bz, 10, -1)  # [bz, 10, C]
        zero_mask = (box.view(bz, 10, 4) == 0).all(dim=-1)  # [bz, 10]
        local_visual_feat[zero_mask] = 0
        # pdb.set_trace()
        return global_visual_feat, local_visual_feat












