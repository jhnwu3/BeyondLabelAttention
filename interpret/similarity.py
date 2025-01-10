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
from models.dictionary import SparseAutoEncoderGG
from interpret.utils import get_f_acts_activated, get_top_tokens_mag_across_feature_ids, compare_top_tokens_across_feature_ids, convert_to_str
from torch.nn.functional import cosine_similarity
from sentence_transformers import SentenceTransformer, util



def get_feature_cosine_similarity_memory_safe(sentence_transformer, model, dataloader, text_transform, device , num_batches = 10, k=5, threshold = 0.3, top=None):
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
    if type(model.dictionary) is not SparseAutoEncoderGG:
        f_size = model.dictionary.W_dec.shape[0]
    else:
        f_size = model.dictionary.autoencoder.decoder.weight.shape[1] # shape is different since it is a linear layer
    top_tokens_per_feature = torch.zeros(f_size, k).to(device)
    top_mags_per_feature = torch.zeros(f_size, k).to(device)
    while i < num_batches:  
        batch = next(iterator)
        tokens, targets, attn_mask = batch.data, batch.targets, batch.attention_mask
        b,c,t = tokens.shape
        f_acts, f_ids_activated = get_f_acts_activated(tokens, attn_mask, model, device, threshold=threshold)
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


