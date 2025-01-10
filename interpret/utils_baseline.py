import torch 
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import sys
import os
import pytorch_lightning as pl
import itertools
import pandas as pd
import json
from autoencoders.ica import ICAEncoder
from autoencoders.learned_dict import IdentityReLU, RandomDict
from autoencoders.pca import BatchedPCA, PCAEncoder
from models.dictionary import SPINEAutoEncoder, SparseAutoEncoder, DTYPES, TiedSparseAutoEncoder
from scripts.cli import *
from torch.utils.data import DataLoader
from scripts.past_experiments.train_saenc_fast import LitDictionaryLearning
from src.data.transform import Transform
from torch.nn.functional import cosine_similarity
from sentence_transformers import SentenceTransformer, util
from interpret.utils import compare_top_cls_across_feature_ids, compare_top_tokens_across_feature_ids, get_top_tokens_mag_across_feature_ids


def get_f_acts_activated_baseline(tokens, attn_mask, model : LitDictionaryLearning, pca, device, threshold=0.0):
    b,c,t = tokens.shape
    f_acts = model.get_feature_activations_baseline(tokens.to(device), attn_mask.to(device), pca).detach()
    # f_acts = f_acts.reshape(b, c*t, -1)
    # find most highly activated across a dimension
    f_ids_activated = f_acts.max(dim=0).values > threshold
    # print(f_ids_activated.shape)
    f_ids_activated = torch.nonzero(f_ids_activated) 
    # print(f_ids_activated)
    return f_acts.detach(), f_ids_activated.detach()

def get_top_cls_drop_across_f_id_baseline(lit_model : LitDictionaryLearning, tokens, attn_mask, baseline, f_acts, f_id, k=5):
    cls_diff = lit_model.get_ablated_probability_difference_baseline(tokens, attn_mask, baseline, f_acts=f_acts, f_id=f_id)
    # B x C dimensional
    cls_max_observed_drop = cls_diff.min(dim=0).values # want the MOST NEGATIVE DROP
    topk_cls_drops, topk_cls_idx = torch.topk(cls_max_observed_drop, k, largest=False) # top negative first
    return topk_cls_drops.detach(), topk_cls_idx.detach() # so we can get the most negative drops and their respective classes

# Should return f x k tensor of top k classes for each feature
def get_top_cls_mag_across_feature_ids_baseline(lit_model : LitDictionaryLearning, tokens, attn_mask, baseline, f_acts, f_ids, k=5):
    top_cls_per_feature = torch.zeros(f_acts.shape[1], k).int().to(tokens.device)
    top_mags_per_feature = torch.zeros(f_acts.shape[1], k).to(tokens.device)
    for f_id in f_ids:
        top_cls_drops, top_cls_idx = get_top_cls_drop_across_f_id_baseline(lit_model, tokens, attn_mask, baseline, f_acts, f_id, k=k)
        # print(top_cls_drops.shape)
        # print(top_cls_idx.shape)
        # print(top_cls_per_feature.shape)
        # print(top_mags_per_feature.shape)
        top_cls_per_feature[f_id] = top_cls_idx.int().detach()
        top_mags_per_feature[f_id] = top_cls_drops.detach()
    return top_cls_per_feature, top_mags_per_feature

def get_sparse_top_cls_per_feature_baseline(dataloader, lit_model : LitDictionaryLearning, baseline, device, threshold, num_batches=None, k=5):
    iterator = iter(dataloader)
    top_cls_per_feature = torch.zeros(lit_model.dictionary.W_dec.shape[0], k).to(device)
    top_mags_per_feature = torch.zeros(lit_model.dictionary.W_dec.shape[0], k).to(device)
    all_f_ids_activated = torch.tensor([]).int()
    i = 0
    if num_batches == None:
        num_batches = len(dataloader)

    while i < num_batches:
        batch = next(iterator)
        tokens, targets, attn_mask = batch.data, batch.targets, batch.attention_mask
        f_acts, f_ids_activated = get_f_acts_activated_baseline(tokens.to(device), attn_mask.to(device), lit_model, baseline, device, threshold=threshold)
        
        top_cls_across_feature_ids, top_mags_across_feature_ids = get_top_cls_mag_across_feature_ids_baseline(lit_model=lit_model, 
                                                                                                     tokens=tokens.to(device),
                                                                                                     attn_mask=attn_mask,
                                                                                                     baseline=baseline,
                                                                                                     f_acts=f_acts,
                                                                                                     f_ids=f_ids_activated,
                                                                                                    k=k)
        top_cls_per_feature, top_mags_per_feature = compare_top_cls_across_feature_ids(top_cls_per_feature,
                                                                                        top_cls_across_feature_ids, 
                                                                                        top_mags_per_feature,
                                                                                          top_mags_across_feature_ids, k)
        i+=1
        # get the set of all the unique feature ids we see.
        all_f_ids_activated = torch.cat([all_f_ids_activated, f_ids_activated.view(-1).detach().cpu()]).unique()
        
    return top_cls_per_feature, top_mags_per_feature, all_f_ids_activated


def get_sparse_tokens_cls_feature_baseline(dataloader, lit_model : LitDictionaryLearning, baseline, device, threshold, num_batches=None, k=8):
    iterator = iter(dataloader)
    top_cls_per_feature = torch.zeros(baseline.get_learned_dict().shape[0], k).to(device)
    top_cls_mags_per_feature = torch.zeros(baseline.get_learned_dict().shape[0], k).to(device)

    top_tokens_per_feature = torch.zeros(baseline.get_learned_dict().shape[0], k).to(device)
    top_tokens_mags_per_feature = torch.zeros(baseline.get_learned_dict().shape[0], k).to(device)

    all_f_ids_activated = torch.tensor([]).int()
    i = 0
    if num_batches == None:
        num_batches = len(dataloader)

    while i < num_batches:
        batch = next(iterator)
        tokens, targets, attn_mask = batch.data, batch.targets, batch.attention_mask
        f_acts, f_ids_activated = get_f_acts_activated_baseline(tokens.to(device), attn_mask.to(device), lit_model, baseline, device, threshold=threshold)
        top_cls_across_feature_ids, top_cls_mags_across_feature_ids = get_top_cls_mag_across_feature_ids_baseline(lit_model=lit_model, 
                                                                                                     tokens=tokens.to(device),
                                                                                                     attn_mask=attn_mask.to(device),
                                                                                                     baseline=baseline,
                                                                                                     f_acts=f_acts,
                                                                                                     f_ids=f_ids_activated,
                                                                                                    k=k)
        top_cls_per_feature, top_cls_mags_per_feature = compare_top_cls_across_feature_ids(top_cls_per_feature,
                                                                                        top_cls_across_feature_ids, 
                                                                                        top_cls_mags_per_feature,
                                                                                          top_cls_mags_across_feature_ids, 
                                                                                          k)
        top_tokens_across_feature_ids, top_tokens_mags_across_feature_ids = get_top_tokens_mag_across_feature_ids(f_acts, tokens.to(device), k=k)
        top_tokens_per_feature, top_tokens_mags_per_feature = compare_top_tokens_across_feature_ids(top_tokens_per_feature, top_tokens_across_feature_ids, top_tokens_mags_per_feature, top_tokens_mags_across_feature_ids, k)

        i+=1
        # get the set of all the unique feature ids we see.
        all_f_ids_activated = torch.cat([all_f_ids_activated, f_ids_activated.view(-1).detach().cpu()]).unique()
        
    return top_cls_per_feature, top_cls_mags_per_feature, top_tokens_per_feature, top_tokens_mags_per_feature, all_f_ids_activated
