import torch 
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import sys
import os
import pytorch_lightning as pl
import itertools
import pandas as pd
import re
import json
from nltk.corpus import stopwords
from autoencoders.ica import ICAEncoder
from autoencoders.learned_dict import IdentityReLU, RandomDict
from autoencoders.pca import BatchedPCA, PCAEncoder
from scripts.cli import *
from torch.utils.data import DataLoader
from scripts.past_experiments.train_saenc_fast import LitDictionaryLearning
from src.data.transform import Transform
from torch.nn.functional import cosine_similarity
from sentence_transformers import SentenceTransformer, util
from interpret.utils import inverse_transform_from_indices



def sparse_aenc_classification_baseline(df, lit_model : LitDictionaryLearning, dictionary_mapped : dict, baseline, device, label_transform, quantile=0.1):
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
        # print(plm_activation.shape)
        f_acts = baseline.encode(plm_activation.to(device).unsqueeze(0)).squeeze()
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