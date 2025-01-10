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
import nltk
import re
from nltk.corpus import stopwords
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
from interpret.utils import inverse_transform_from_indices, convert_to_str

def get_token_ids_of_stopwords(text_transform):
    nltk.download('stopwords')
    stop_words = set(stopwords.words('english'))
    token_ids = []
    
    for word in stop_words:
        print(word)
        token_ids.append(text_transform.transform(word)['input_ids'][0,1].item()) 
    # print(token_ids)
    return token_ids

# Convert to string first, then remove whitespace, so we can get accurate comparisons (apparently there's multiple token ids for the same word)
def get_stopwords():
    nltk.download('stopwords')
    stop_words = set(stopwords.words('english'))
    return stop_words

def no_whitespace(word):
    return re.sub(r"\s+", "", word)

def get_most_relevant_extraneous_tokens(dataloader, model : LitDictionaryLearning, text_transform, device, n_batches=10, quantile= 0.95):
    i = 0
    iterator = iter(dataloader)
    if n_batches == None:
        n_batches = len(dataloader) # use all if None
    print("n_batches:", n_batches)
    stopwords = get_stopwords()# tokens and their plms we want to store. 
    # start small, but we'll use dask or zarr to store some other time. 
    human_words = []
    hidden_activations = []
    respective_cls = []
    while i < n_batches: 
        batch = next(iterator)
        tokens, targets, attn_mask = batch.data, batch.targets, batch.attention_mask
        b,c,t = tokens.shape
        for note in range(b):
            note_tokens = tokens[note].unsqueeze(0)
            note_targets = targets[note].unsqueeze(0)
            note_attn_mask = attn_mask[note].unsqueeze(0)

            og_pred = None
            og_hidden_out = model.lm.get_hidden_output(note_tokens.to(device), note_attn_mask.to(device))
            og_hidden_out = og_hidden_out.view(1,c*t,-1)
            with torch.no_grad():
                og_pred = torch.sigmoid(model.lm.get_reconstructed_logits(og_hidden_out))
            og_top_softmax, top_cls_idx = og_pred.max(dim=1) # get back the top class for each example, will do top k later.
            label_attn = model.lm.attention.attn.detach()
            # top_cls_attn= top_cls.unsqueeze(1).unsqueeze(2).expand(-1,-1, label_attn.shape[2])
            
            token_attn_top_cls = label_attn.squeeze()[top_cls_idx]
            threshold = torch.quantile(token_attn_top_cls, quantile, dim=1)
            relevant_tokens = token_attn_top_cls >= threshold
            relevant_tokens = torch.nonzero(relevant_tokens.view(-1))
            for idx in relevant_tokens:
               
                token_id = note_tokens.to(device).view(-1)[idx].squeeze()
                # token_id = token_id.cpu().item()
                # convert to string, what is it?
                token_str = no_whitespace(convert_to_str(token_id.view(1,1,-1), text_transform)[0][0]).lower()
                if token_str in stopwords:
                    human_words.append(token_str)
                    hidden_activations.append(og_hidden_out[0,idx])
                    respective_cls.append(top_cls_idx.item())

        i+=1
        
    hidden_activations = torch.cat(hidden_activations, dim=0).cpu()
    respective_cls = torch.tensor(respective_cls)
    print("Number of Highly Activated Stop Words:", len(human_words))
    print(hidden_activations.shape)
    print(respective_cls.shape)
    data_dict = {"words": human_words, "hidden_activations": hidden_activations, "attn_cls": respective_cls}    
    return data_dict


def sparse_aenc_classification(df, lit_model : LitDictionaryLearning, dictionary_mapped : dict, device, label_transform, quantile=0.1):
    hidden_activations = df["hidden_activations"]
    attn_labeled_cls = df["attn_cls"]
    attn_labeled_cls_str = inverse_transform_from_indices(attn_labeled_cls, label_transform)
    n,d = hidden_activations.shape 

    nSet = 0
    nFids = 0 
    nOverLap = float(0)
    nIsTopClass = float(0)
    for i in range(n):
        plm_activation = hidden_activations[i]
        loss, x_reconstruct, f_acts, l2_loss, l1_loss = lit_model.dictionary(plm_activation.to(device))
        # get fids activated
        # print("f_acts:")
        # print(f_acts.shape)
        threshold = torch.quantile(f_acts, quantile)
        f_ids = f_acts > threshold
        f_ids = torch.nonzero(f_ids).squeeze()

        label = attn_labeled_cls_str[i]
        # print("label")
        # print(label)
        all_fid_top_classes = []
        all_fid_just_top_class = []

        # print("f_ids")
        # print(f_ids.shape)
        # print(f_ids)
        # print(len(f_ids.shape))
        if len(f_ids.shape) == 0:
            f_ids = f_ids.unsqueeze(0)
        for f_id in f_ids:
            top_classes = dictionary_mapped[str(f_id.item())]["top_classes"]
            # print("top classes")
            # print(top_classes)
            all_fid_top_classes += top_classes
            top_class = top_classes[0]
            all_fid_top_classes.append(top_class)

        all_fid_top_classes = set(all_fid_top_classes)
        if label in all_fid_top_classes:
            nOverLap += 1
        if label in all_fid_just_top_class:
            nIsTopClass += 1
        nSet += len(all_fid_top_classes)
        nFids += len(f_ids)
    print("average prediction set size:", nSet / n)
    print("average feature set size:", nFids / n)
    return nOverLap / n, nIsTopClass / n


