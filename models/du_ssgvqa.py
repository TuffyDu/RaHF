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


        self.vision_proj = nn.Linear(1536, config['model']['embed_dim'])


        self.tokenizer = AutoTokenizer.from_pretrained(config['model']['Text_encoder']['pretrained'],
                                                       trust_remote_code=True)
        bert_config = BertConfig.from_pretrained(config['model']['Text_encoder']['pretrained'])
        self.text_encoder = BertModel.from_pretrained(config['model']['Text_encoder']['pretrained'],
                                                      config=bert_config)

        for param in self.text_encoder.parameters():
            param.requires_grad = False

        content_width = self.text_encoder.config.hidden_size
        self.text_proj = nn.Linear(content_width,
                                      config['model']['embed_dim'])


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
        self.n_ctx = 4

        self.ctx = nn.Parameter(torch.randn(self.n_ctx, content_width))


        features, self.tool_data = SurgicalToolGraph()
        self.model_gnn = GCN(input_dim=features.shape[1],
                        hidden_dim=256,
                        output_dim=config['model']['embed_dim'])
        self.graph_embedding = self.model_gnn(self.tool_data)







        self.coord_encoder = SinusoidalBoxEncoder(num_freqs=16, embed_dim=config['model']['embed_dim'])


        self.PriorMlp = nn.Sequential(
            nn.Linear(config['model']['embed_dim']*3, config['model']['embed_dim']),
            nn.ReLU(),
            nn.Linear(config['model']['embed_dim'], config['model']['embed_dim']),
            nn.ReLU(),
            nn.Linear(config['model']['embed_dim'], config['model']['embed_dim'])
        )









        self.Gated_Fusion = GatedFusionLayer(config['model']['embed_dim'],
                                             config['model']['embed_dim'],
                                             config['model']['embed_dim'])







        self.top_k = config['model']['top_k']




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



        self.answer_classifier = nn.Sequential(
            nn.Linear(config['model']['embed_dim'], 256),
            nn.ReLU(),
            nn.Linear(256, config['model']['num_class'])
        )

        self.fn = nn.CrossEntropyLoss()



    def forward(self, global_feat, local_feat, image, question, label, local_box, detect_label, is_train=True):

        global_embeddings, local_embeddings = self.vision_encoder(image, local_box)
        global_feat, local_feat = global_embeddings, local_embeddings










        question_token = self.tokenizer(question,
                                        padding='longest',
                                        truncation=True,
                                        max_length=self.config['dataset']['max_words'],
                                        return_tensors='pt').to(label.device)
        question_encoder = self.text_encoder(question_token.input_ids,
                                             attention_mask=question_token.attention_mask,
                                             return_dict=True)
        question_encoder = self.text_proj(question_encoder.last_hidden_state)
        CLS_feat = question_encoder[:, 0, :]

        class_ids = [0,1,2,3,4,5,6,7,8,9,100]
        label_embeddings_set = self.encode_detectlabel(class_ids)


        bz, num_objects = detect_label.shape
        detect_label = detect_label.cpu().tolist()
        flat_labels = sum(detect_label, [])


        indices = [min(l, 10) for l in flat_labels]



        label_embeddings_set = label_embeddings_set.to(label.device)
        object_embeddings_flat = label_embeddings_set[indices]


        object_embeddings = object_embeddings_flat.reshape(bz, num_objects, -1)



        tool_data = self.tool_data.to(label.device)
        graph_embedding_set = self.model_gnn(tool_data)
        graph_embeddings_flat = graph_embedding_set[indices]
        graph_embeddings = graph_embeddings_flat.reshape(bz, num_objects, -1)


        coord_feat = self.coord_encoder(local_box)



        local_visual_feat = self.vision_proj(local_feat)
        mask = (local_feat.sum(dim=-1, keepdim=True) == 0)
        local_visual_embeddings = local_visual_feat * (~mask).float()
        coord_embeddings = coord_feat * (~mask).float()
        object_embeddings = object_embeddings * (~mask).float()

        global_visual_feat = self.vision_proj(global_feat)


        batch_size, num_local_regions, projection_dim = local_visual_embeddings.shape
        CLS_feats = CLS_feat.unsqueeze(1).expand(-1, num_local_regions, -1)
        visual_similarity = F.cosine_similarity(CLS_feats, local_visual_embeddings, dim=-1)
        object_similarity = F.cosine_similarity(CLS_feats, object_embeddings, dim=-1)





        visual_similarity[mask.squeeze(-1)] = float('-inf')
        object_similarity[mask.squeeze(-1)] = float('-inf')

        visual_similarity_p = F.softmax(visual_similarity, dim=-1)
        object_similarity_p = F.softmax(object_similarity, dim=-1)
        similarity = visual_similarity_p + object_similarity_p







        top_k_indices = torch.topk(similarity, k=self.top_k, dim=-1).indices
        best_local_features = torch.stack(
            [local_visual_embeddings[i, top_k_indices[i]] for i in range(batch_size)]
        )
        best_coord_features = torch.stack(
            [coord_embeddings[i, top_k_indices[i]] for i in range(batch_size)]
        )
        best_tool_features = torch.stack(
            [graph_embeddings[i, top_k_indices[i]] for i in range(batch_size)]
        )




        concatenated_features = torch.cat([best_local_features, best_coord_features, best_tool_features], dim=-1)



        local_guided_feat = self.PriorMlp(concatenated_features)













        global_guided_feat = global_visual_feat.unsqueeze(1)




        f0 = self.Gated_Fusion(CLS_feat, global_guided_feat.squeeze(1))
        local_guided_feats = [self.Gated_Fusion(CLS_feat, local_guided_feat[:, i, :]) for i in range(self.top_k)]


        local_feats_tensor = torch.stack(local_guided_feats, dim=1)

        fused_feature = [self.moe_fusion(local_feats_tensor[:, i, :]) for i in range(self.top_k)]

        fused_feature_tensor = torch.stack(fused_feature, dim=1)


        fused_feat = self.fusion_encoder( torch.cat([f0.unsqueeze(1), fused_feature_tensor], dim=1))[:, 0, :]





        logits = self.answer_classifier(fused_feat)

        if is_train:

            focal_loss = self.fn(logits, label)
            contrastive_loss = compute_contrastive_loss(local_visual_embeddings, object_embeddings)
            loss = focal_loss + contrastive_loss
            return loss
        else:
            return logits

    def build_prompts(self, class_ids):
            prompts = []
            for cid in class_ids:

                name = self.object_labels.get(cid, f"unknown_class_{cid}")


                ctx_placeholders = " ".join([f"[CTX{i}]" for i in range(self.n_ctx)])


                prompts.append(f"{ctx_placeholders} {name}")

            return prompts

    def encode_detectlabel(self, class_ids):

        prompts = self.build_prompts(class_ids)
        tokenized = self.tokenizer(prompts, return_tensors='pt', padding=True).to(self.ctx.device)


        inputs_embeds = self.text_encoder.embeddings.word_embeddings(tokenized.input_ids)


        for i, prompt in enumerate(prompts):
            for j in range(self.n_ctx):
                ctx_token = f"[CTX{j}]"
                if ctx_token in prompt:

                    pos = prompt.split().index(ctx_token) + 1
                    inputs_embeds[i, pos] = self.ctx[j]


        outputs = self.text_encoder(
            inputs_embeds=inputs_embeds,
            attention_mask=tokenized.attention_mask
        )


        text_features = outputs.last_hidden_state[:, 0, :]


        return self.text_proj(text_features)

def compute_contrastive_loss(local_visual_embeddings, object_embeddings, temperature=0.10):
    batch_size, num_regions, dim = local_visual_embeddings.shape


    local_visual_embeddings = F.normalize(local_visual_embeddings, p=2, dim=-1)
    object_embeddings = F.normalize(object_embeddings, p=2, dim=-1)


    visual_mask = (local_visual_embeddings.sum(dim=-1) != 0).float()
    object_mask = (object_embeddings.sum(dim=-1) != 0).float()
    valid_mask = visual_mask * object_mask

    total_loss = 0.0
    valid_pairs = 0



    for i in range(num_regions):

        visual_feat_i = local_visual_embeddings[:, i, :]
        object_feat_i = object_embeddings[:, i, :]


        valid_i = valid_mask[:, i]

        if valid_i.sum() == 0:
            continue

        valid_pairs += 1


        pos_sim = torch.sum(visual_feat_i * object_feat_i, dim=-1)
        pos_sim = pos_sim / temperature


        neg_sim_list = []
        for j in range(num_regions):
            if i == j:
                continue

            visual_feat_j = local_visual_embeddings[:, j, :]
            object_feat_j = object_embeddings[:, j, :]


            neg_sim_visual_object = torch.sum(visual_feat_i * object_feat_j, dim=-1)
            neg_sim_object_visual = torch.sum(object_feat_i * visual_feat_j, dim=-1)


            valid_j = valid_mask[:, j]
            valid_neg = valid_i * valid_j

            neg_sim_visual_object = neg_sim_visual_object * valid_neg
            neg_sim_object_visual = neg_sim_object_visual * valid_neg

            neg_sim_list.extend([neg_sim_visual_object, neg_sim_object_visual])



        all_sim = torch.cat([pos_sim.unsqueeze(1)] + [s.unsqueeze(1) for s in neg_sim_list], dim=1)


        labels = torch.zeros(batch_size, dtype=torch.long, device=local_visual_embeddings.device)
        loss = F.cross_entropy(all_sim, labels, reduction='none')


        loss = loss * valid_i
        total_loss += loss.sum()




    if valid_pairs == 0:
        return torch.tensor(0.0, device=local_visual_embeddings.device)

    return total_loss / (valid_pairs * batch_size)

def SurgicalToolGraph():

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


    instruments = ['bipolar_forceps',
                   'prograsps_forceps',
                   'monopolar_curved_scissors',
                   'clip_applier',
                   'suction',
                   'ultrasound_probe',
                   'large_needle_driver',
                   'stapler']


    df = pd.DataFrame(data, index=instruments)

    row_sums = df.sum(axis=1)


    df_frequency = df.div(row_sums, axis=0)

    G = nx.Graph()


    for instrument in instruments:
        G.add_node(instrument, type='instrument')


    states = df.columns.tolist()
    for state in states:
        G.add_node(state, type='state')


    threshold = 0
    for instrument in instruments:
        for state in states:
            freq = df_frequency.loc[instrument, state]
            if freq > threshold:
                G.add_edge(instrument, state, weight=freq)


    nodes = list(G.nodes)
    num_nodes = len(nodes)
    node_types = [G.nodes[n]['type'] for n in nodes]


    unique_types = list(set(node_types))
    type_to_idx = {t: i for i, t in enumerate(unique_types)}


    features = []
    for node in nodes:

        type_feature = [0] * len(unique_types)
        type_feature[type_to_idx[G.nodes[node]['type']]] = 1


        if G.nodes[node]['type'] == 'instrument':
            freq_features = df_frequency.loc[node].tolist()
        else:

            freq_features = [0] * len(states)


        combined_feature = type_feature + freq_features
        features.append(combined_feature)

    features = torch.FloatTensor(features)


    edge_index = []
    for edge in G.edges:
        u = nodes.index(edge[0])
        v = nodes.index(edge[1])
        edge_index.append([u, v])
        edge_index.append([v, u])

    edge_index = torch.LongTensor(edge_index).t().contiguous()


    data = Data(x=features, edge_index=edge_index)

    return features, data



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
    def __init__(self, num_freqs=16, embed_dim=512):
        super().__init__()
        self.num_freqs = num_freqs
        self.embed_dim = embed_dim
        self.freq_bands = 1000 ** (torch.arange(0, num_freqs, dtype=torch.float32) / num_freqs)
        self.proj = nn.Linear(4 * num_freqs * 2, embed_dim)

    def forward(self, box):

        box = box.unsqueeze(-1)
        freqs = self.freq_bands.to(box.device)


        angles = box / freqs


        sin = torch.sin(angles)
        cos = torch.cos(angles)


        pos_embed = torch.cat([sin, cos], dim=-1)


        pos_embed = pos_embed.view(box.shape[0], box.shape[1], -1)


        return self.proj(pos_embed)

class CrossAttentionFusion(nn.Module):
    def __init__(self, embed_dim, num_heads=4):
        super().__init__()
        self.attn_coord = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, batch_first=True)
        self.attn_tool = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, batch_first=True)

    def forward(self, I, C, P):


        C_attn, _ = self.attn_coord(query=I, key=C, value=C)
        P_attn, _ = self.attn_tool(query=I, key=P, value=P)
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

        self.experts = nn.ModuleList([SparseExpert(input_dim, output_dim) for _ in range(self.num_experts)])
        self.gate = nn.Linear(input_dim, self.num_experts)

    def forward(self, x):






        gate_scores = self.gate(x)

        gate_scores = gate_scores.mean(dim=-1)

        gate_weights = F.softmax(gate_scores, dim=1)



        expert_outputs = [self.experts[i](x[:, i, :]) for i in range(self.num_experts)]
        expert_outputs = torch.stack(expert_outputs, dim=1)


        fused_result = torch.sum(gate_weights.unsqueeze(-1) * expert_outputs, dim=1)



        return fused_result


class DenseMoE(nn.Module):
    def __init__(self, input_size, hidden_size, num_experts=3, router_top_k=2):
        super(DenseMoE, self).__init__()


        self.router = nn.Linear(input_size, num_experts)


        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(input_size, hidden_size),
                nn.ReLU(),
                nn.Linear(hidden_size, input_size)
            ) for _ in range(num_experts)])


    def forward(self, x):

        router_output = self.router(x)



        router_probs = torch.softmax(router_output, dim=-1)


        expert_outputs = [expert(x) for expert in self.experts]


        expert_outputs_stack = torch.stack(expert_outputs, dim=1)

        fused_result = torch.sum(router_probs.unsqueeze(-1) * expert_outputs_stack, dim=1)


        return fused_result


class GatedFusionLayer(nn.Module):
    def __init__(self, size_in1, size_in2, size_out):
        super().__init__()
        self.size_in1, self.size_in2, self.size_out = size_in1, size_in2, size_out


        weights_hidden1 = torch.Tensor(size_out, size_in1)
        self.weights_hidden1 = nn.Parameter(weights_hidden1)


        weights_hidden2 = torch.Tensor(size_out, size_in2)
        self.weights_hidden2 = nn.Parameter(weights_hidden2)


        weight_sigmoid = torch.Tensor(size_out * 2)
        self.weight_sigmoid = nn.Parameter(weight_sigmoid)


        nn.init.kaiming_uniform_(self.weights_hidden1, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.weights_hidden2, a=math.sqrt(5))


        fan_in = size_out * 2
        bound = 1 / math.sqrt(fan_in)
        nn.init.uniform_(self.weight_sigmoid, -bound, bound)


        self.tanh_f = nn.Tanh()
        self.sigmoid_f = nn.Sigmoid()

    def forward(self, x1, x2):

        h1 = self.tanh_f(torch.mm(x1, self.weights_hidden1.t()))
        h2 = self.tanh_f(torch.mm(x2, self.weights_hidden2.t()))


        x = torch.cat((h1, h2), dim=1)


        z = self.sigmoid_f(torch.matmul(x, self.weight_sigmoid.t()))


        fused_feat = z.view(z.size()[0], 1) * h1 + (1 - z).view(z.size()[0], 1) * h2
        return fused_feat


class FocalLoss(nn.Module):
    def __init__(self, alpha=0.5, gamma=1.5):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits, targets):
        ce_loss = F.cross_entropy(logits, targets, reduction="none")
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        return focal_loss.mean()


class ConvNeXtTinyFeatureExtractor(nn.Module):
    def __init__(self):
        super(ConvNeXtTinyFeatureExtractor, self).__init__()


        model = timm.create_model("convnext_large", pretrained=False)
        pdb.set_trace










        self.model = nn.Sequential(*(list(model.children())[:-2]))


        self.pooling_and_mapping = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Tanh(),
        )

    def forward(self, image, box):

        image_output = self.model(image)
        bz, C, H_feat, W_feat = image_output.shape


        image_embeds = torch.flatten(image_output, start_dim=2)

        global_visual_feat = self.pooling_and_mapping(image_embeds)



        num_boxes = box.shape[1]
        box = box.view(-1, 4)


        scaled_boxes = torch.zeros_like(box, device=image.device)


        non_zero_mask = ~(box == 0).all(dim=1)
        if non_zero_mask.any():

            cx, cy, w, h = box[non_zero_mask].unbind(-1)
            x1 = (cx - w/2) * W_feat
            y1 = (cy - h/2) * H_feat
            x2 = (cx + w/2) * W_feat
            y2 = (cy + h/2) * H_feat

            scaled_boxes[non_zero_mask] = torch.stack([x1, y1, x2, y2], dim=-1)


        batch_indices = torch.arange(bz, device=image.device)
        batch_indices = batch_indices.repeat_interleave(num_boxes).unsqueeze(1)
        roi_boxes = torch.cat([batch_indices, scaled_boxes], dim=1)


        pooled_features = roi_pool(
            image_output,
            roi_boxes,
            output_size=(1, 1),
            spatial_scale=1.0
        )


        local_visual_feat = pooled_features.view(bz, num_boxes, -1)
        zero_mask = (box.view(bz, num_boxes, 4) == 0).all(dim=-1)
        local_visual_feat[zero_mask] = 0

        return global_visual_feat, local_visual_feat












