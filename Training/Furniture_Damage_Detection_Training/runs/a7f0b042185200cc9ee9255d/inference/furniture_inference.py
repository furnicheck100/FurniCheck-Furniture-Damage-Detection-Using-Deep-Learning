# furniture_inference.py
# Shared modelling + inference code for the furniture damage detector (training notebook 02 imports this same file,
# so training-time and deployment-time code cannot drift apart).
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

DINO_CKPT = 'facebook/dinov2-base'
CLIP_CKPT = 'openai/clip-vit-base-patch16'
CLIP_RES = 224
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
CLIP_MEAN, CLIP_STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
UNCERTAIN = 'Uncertain - Manual Review Required'


# ----------------------------------------------------------------------------------------------------- helpers
def normalize(x_uint8, mean, std, flip=False):
    # uint8 [B,3,H,W] -> normalised float32. No resizing and no cropping: the shared preprocessing already did that.
    x = x_uint8.float() / 255.0
    if flip:
        x = torch.flip(x, dims=[3])
    m = torch.tensor(mean, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    s = torch.tensor(std, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    return (x - m) / s


def freeze(model):
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def load_dino(device, ckpt=DINO_CKPT):
    from transformers import Dinov2Model
    return freeze(Dinov2Model.from_pretrained(ckpt).to(device))


def load_clip(device, ckpt=CLIP_CKPT):
    from transformers import CLIPVisionModelWithProjection     # vision tower + projection only (no text tower)
    return freeze(CLIPVisionModelWithProjection.from_pretrained(ckpt).to(device))


@torch.no_grad()
def dino_features(model, x_uint8, flip=False):
    # returns (CLS token, mean of patch tokens), both [B, D], from a frozen DINOv2 in eval mode
    assert not model.training and x_uint8.shape[-1] == x_uint8.shape[-2], 'DINOv2 must be in eval mode and inputs square'
    x = normalize(x_uint8.to(next(model.parameters()).device), IMAGENET_MEAN, IMAGENET_STD, flip)
    h = model(pixel_values=x).last_hidden_state
    assert h.shape[1] == (x.shape[-1] // 14)**2 + 1, "Unexpected DINOv2 token count"
    return h[:, 0], h[:, 1:].mean(dim=1)


@torch.no_grad()
def clip_features(model, x_uint8, flip=False):
    assert not model.training and tuple(x_uint8.shape[-2:]) == (CLIP_RES, CLIP_RES), 'CLIP needs eval mode and 224x224 inputs'
    x = normalize(x_uint8.to(next(model.parameters()).device), CLIP_MEAN, CLIP_STD, flip)
    return model(pixel_values=x).image_embeds


def pick_representation(cls_tok, mean_tok, rep):
    if rep == 'cls':
        return cls_tok
    if rep == 'mean':
        return mean_tok
    if rep == 'both':
        return torch.cat([cls_tok, mean_tok], dim=1)
    raise ValueError(rep)


# ------------------------------------------------------------------------------------------- trainable modules
class FusionNet(nn.Module):
    # DINOv2 -> Linear -> LayerNorm \
    #                                 -> adaptive gate (softmax over 2) -> weighted sum -> Linear(1)  (no MLP head)
    # CLIP   -> Linear -> LayerNorm /
    def __init__(self, d_dino, d_clip, d=128, gate='adaptive', dropout=0.2):
        super().__init__()
        self.proj_d, self.proj_c = nn.Linear(d_dino, d), nn.Linear(d_clip, d)
        self.norm_d, self.norm_c = nn.LayerNorm(d), nn.LayerNorm(d)
        self.gate = nn.Linear(2 * d, 2) if gate == 'adaptive' else None     # 'fixed' = equal weights (ablation control)
        if self.gate is not None:
            nn.init.zeros_(self.gate.weight)
            nn.init.zeros_(self.gate.bias)                                    # starts at 0.5 / 0.5
        self.static_logits = nn.Parameter(torch.zeros(2)) if gate == 'static' else None
        self.drop, self.out = nn.Dropout(dropout), nn.Linear(d, 1)

    def forward(self, xd, xc, return_weights=False):
        a, b = self.norm_d(self.proj_d(xd)), self.norm_c(self.proj_c(xc))
        w = torch.softmax(self.gate(torch.cat([a, b], dim=1)), dim=1) if self.gate is not None \
            else torch.full((a.shape[0], 2), 0.5, device=a.device, dtype=a.dtype)
        if self.static_logits is not None: w = torch.softmax(self.static_logits,dim=0).expand(a.shape[0],-1)
        z = w[:, :1] * a + w[:, 1:] * b
        logit = self.out(self.drop(z)).squeeze(1)
        return (logit, w) if return_weights else logit


class Student(nn.Module):
    # MobileNetV3-Large (ImageNet weights) with the classifier replaced by ONE linear binary output layer.
    # Takes RGB floats in [0, 1]; ImageNet normalisation is part of the model.
    def __init__(self, pretrained=True):
        super().__init__()
        from torchvision.models import mobilenet_v3_large, MobileNet_V3_Large_Weights
        net = mobilenet_v3_large(weights=MobileNet_V3_Large_Weights.IMAGENET1K_V1 if pretrained else None)
        self.features, self.pool = net.features, net.avgpool
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(960, 1))
        self.register_buffer('mean', torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, x01):
        x = (x01 - self.mean) / self.std
        return self.head(self.pool(self.features(x)).flatten(1)).squeeze(1)


# ------------------------------------------------------------------------------------- calibration / decisions
def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))


def apply_calibration(z, cal):
    z = np.asarray(z, dtype=np.float64)
    if cal['method'] == 'platt':
        return sigmoid(cal['a'] * z + cal['b'])
    if cal['method'] == 'temperature':
        return sigmoid(z / cal['T'])
    return sigmoid(z)


def binary_entropy_bits(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1 - 1e-12)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def decide(p_damaged, t_low, t_high, theta=0.5):
    p = np.asarray(p_damaged, dtype=np.float64)
    return np.where((p > t_low) & (p < t_high), UNCERTAIN, np.where(p >= theta, 'Damaged', 'Good'))


# ------------------------------------------------------------------------------------------------ predictor
class FurniturePredictor:
    # Loads the artefacts listed in <root>/configs/deployment_config.json and maps an ORIGINAL image to a decision.
    def __init__(self, root, device=None, cfg=None):
        self.root = Path(root)
        sys.path.insert(0, str(self.root / 'inference'))
        import furniture_preprocessing as fp
        self.fp = fp
        self.cfg = cfg if cfg is not None else json.loads((self.root / 'configs' / 'deployment_config.json').read_text())
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.kind = self.cfg['model_kind']
        self.cal = self.cfg.get('calibration', {'method': 'none'})
        self.thr = self.cfg.get('thresholds', {'t_low': 0.5, 't_high': 0.5})
        if self.kind == 'student':
            self.sizes = (224,)
            self.net = Student(pretrained=False).to(self.device)
            ckpt = torch.load(self.root / self.cfg['student']['weights'], map_location=self.device, weights_only=False)
            self.net.load_state_dict(ckpt['state_dict'])
            self.net.eval()
        else:
            t = self.cfg['teacher']
            self.res, self.rep, self.use_clip = t['res'], t['rep'], t['use_clip']
            self.sizes = tuple(sorted({self.res} | ({CLIP_RES} if self.use_clip else set())))
            self.dino = load_dino(self.device, t.get('dino_ckpt', DINO_CKPT))
            self.clip = load_clip(self.device, t.get('clip_ckpt', CLIP_CKPT)) if self.use_clip else None
            if self.kind == 'lr':
                import joblib
                self.pipe = joblib.load(self.root / t['artifact'])
            else:
                ck = torch.load(self.root / t['artifact'], map_location=self.device, weights_only=False)
                self.sc = {k: (torch.as_tensor(ck[k + '_mean'], dtype=torch.float32, device=self.device),
                               torch.as_tensor(ck[k + '_scale'], dtype=torch.float32, device=self.device)) for k in ('d', 'c')}
                self.net = FusionNet(ck['d_dino'], ck['d_clip'], ck['proj_dim'], ck['gate'], ck['dropout']).to(self.device)
                self.net.load_state_dict(ck['state_dict'])
                self.net.eval()

    @torch.no_grad()
    def logits_from_tensors(self, batch):
        # batch: {size: uint8 tensor [B,3,size,size]} -> raw logits (numpy)
        if self.kind == 'student':
            return self.net(batch[224].to(self.device).float() / 255.0).float().cpu().numpy()
        cls_tok, mean_tok = dino_features(self.dino, batch[self.res])
        fd = pick_representation(cls_tok, mean_tok, self.rep)
        fc = clip_features(self.clip, batch[CLIP_RES]) if self.use_clip else None
        if self.kind == 'lr':
            feats = torch.cat([fd, fc], dim=1) if fc is not None else fd
            return self.pipe.decision_function(feats.float().cpu().numpy())
        xd = (fd - self.sc['d'][0]) / self.sc['d'][1]
        xc = (fc - self.sc['c'][0]) / self.sc['c'][1]
        return self.net(xd, xc).float().cpu().numpy()

    def tensors_from_source(self, source):
        canvases, _ = self.fp.preprocess_image(source, self.sizes)         # the SAME shared preprocessing as training
        return {s: torch.from_numpy(np.asarray(canvases[s]).copy()).permute(2, 0, 1).unsqueeze(0) for s in self.sizes}

    def predict(self, source):
        z = float(self.logits_from_tensors(self.tensors_from_source(source))[0])
        p = float(apply_calibration(z, self.cal))
        t_low, t_high = self.thr['t_low'], self.thr['t_high']
        decision = str(decide(p, t_low, t_high, self.thr.get("classification", 0.5)))
        conf, ent = max(p, 1 - p), float(binary_entropy_bits(p))
        level = 'High' if decision == UNCERTAIN else ('Moderate' if conf < 0.8 else 'Low')
        return dict(good_probability=1 - p, damaged_probability=p, decision=decision, uncertainty=level,
                    confidence=conf, entropy_bits=ent, manual_review_required=decision == UNCERTAIN, raw_logit=z)


def format_prediction(d):
    return (f"Good probability: {100 * d['good_probability']:.0f}%\n"
            f"Damaged probability: {100 * d['damaged_probability']:.0f}%\n"
            f"Decision: {d['decision']}\n"
            f"Uncertainty: {d['uncertainty']}\n"
            f"Manual review required: {'Yes' if d['manual_review_required'] else 'No'}")
