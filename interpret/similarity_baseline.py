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
from interpret.utils_baseline import get_f_acts_activated_baseline, get_top_tokens_mag_across_feature_ids, compare_top_tokens_across_feature_ids
from interpret.utils import convert_to_str, get_topk_tokens_attn_across_batches

def get_feature_cosine_similarity_memory_safe_best_case_baseline(sentence_transformer, model, pca : PCAEncoder, dataloader, text_transform, device, num_batches = 10, k=5, threshold = 0.3, top=None):
    avg_cosine_similarity = 0
    total_cosine_compared = 0
    iterator = iter(dataloader)
    i = 0
    if num_batches == None:
        num_batches = len(dataloader)
    # REWRITE: 1. ACCUMULATE A BUNCH OF BATCHES INTO ONE LIST
    # 2. RESHAPE TOKENS INTO PROPER SHAPE FOR GETTING FIDS
    # 3. GET FIDS
    # 4. GET TOKENS FROM FIDS
    # 5. GET EMBEDDINGS FROM TOKENS
    # 6. GET COSINE SIMILARITY
    top_tokens_per_feature = torch.zeros(pca.get_learned_dict().shape[0], k).to(device)
    top_mags_per_feature = torch.zeros(pca.get_learned_dict().shape[0], k).to(device)
    print("PCA Dictionary Shape:", pca.get_learned_dict().shape)
    while i < num_batches:  
        batch = next(iterator)
        tokens, targets, attn_mask = batch.data, batch.targets, batch.attention_mask
        b,c,t = tokens.shape
        f_acts, f_ids_activated = get_f_acts_activated_baseline(tokens, attn_mask, model, pca, device, threshold=threshold) # make sure that the f_acts are in the correct shape!
        top_tokens_across_feature_ids, top_mags_across_feature_ids = get_top_tokens_mag_across_feature_ids(f_acts, tokens.to(device), k=k)
        top_tokens_per_feature, top_mags_per_feature = compare_top_tokens_across_feature_ids(top_tokens_per_feature, 
                                                                                             top_tokens_across_feature_ids, 
                                                                                             top_mags_per_feature,
                                                                                             top_mags_across_feature_ids, 
                                                                                             k=k)
        i+=1 

    if top == None:
        top = top_tokens_per_feature.shape[0]
    else: # do the top feature ids
        top_mags_per_feature, top_mag_idx = top_mags_per_feature.max(dim=1).values.sort(descending=True, dim=0)
        print("DEBUG top_mag_idx:",top_mag_idx.shape)
        print("DEBUG top_tokens_per_feature:", top_tokens_per_feature.shape)
        top_tokens_per_feature = top_tokens_per_feature[top_mag_idx]
        print("DEBUG top_token_per_feature after gather:", top_tokens_per_feature.shape)
    
    for f_id in range(top):
        # print("f_id:", f_id)
        tokens_from_feature = top_tokens_per_feature[f_id, :]
        # if tokens_from_feature.shape[0] == k:
            # print("DEBUG TOKENS:", tokens_from_feature.shape)
            # print(tokens_from_feature)
        str_tokens = convert_to_str(tokens_from_feature.unsqueeze(0).to(torch.int), text_transform)[0]
        print(str_tokens)
        all_combos = list(itertools.combinations(str_tokens, 2))
        for token1, token2 in all_combos:
            embeddings = sentence_transformer.encode([token1], convert_to_tensor=True)
            other_embeddings = sentence_transformer.encode([token2], convert_to_tensor=True)
            cosine_similarities = cosine_similarity(embeddings, other_embeddings)
            avg_cosine_similarity += cosine_similarities
            total_cosine_compared += 1
            
    print("Total Number of F-IDs Inspected:", f_ids_activated.shape)
    return avg_cosine_similarity / total_cosine_compared


def get_laat_cosine_similarity(sentence_transformer, model, dataloader, text_transform, device, num_batches=10, k=4, n_classes=3681, top=None):
    avg_cosine_similarity = 0
    total_cosine_compared = 0
    #for tomorrow, iterate through multiple batches and accumulate multiple labels and tokens
    selected_tokens, topk_attn_mag = get_topk_tokens_attn_across_batches(dataloader, model, device, num_batches=num_batches, k=k, n_classes=n_classes)
    if top is not None: 
        topk_attn_mag, topk_idx = topk_attn_mag.max(dim=1).values.sort(descending=True, dim=0) 
        selected_tokens = selected_tokens[topk_idx] # sort tokens per label
    else:
        top = selected_tokens.shape[0]

    for label in range(top):
        tokens = selected_tokens[label]
        str_tokens = convert_to_str(tokens.unsqueeze(0).to(torch.int), text_transform)[0]
        print(str_tokens)
        all_combos = list(itertools.combinations(str_tokens, 2))
        for token1, token2 in all_combos:
            embeddings = sentence_transformer.encode([token1], convert_to_tensor=True)
            other_embeddings = sentence_transformer.encode([token2], convert_to_tensor=True)
            cosine_similarities = cosine_similarity(embeddings, other_embeddings)
            avg_cosine_similarity += cosine_similarities
            total_cosine_compared += 1
    
    print("Total Number of Labels Inspected:", top)

    return avg_cosine_similarity / total_cosine_compared
