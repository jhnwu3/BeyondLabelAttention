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
from scripts.cli import *
from torch.utils.data import DataLoader
from scripts.past_experiments.train_saenc_fast import LitDictionaryLearning
from src.data.transform import Transform
from torch.nn.functional import cosine_similarity
from sentence_transformers import SentenceTransformer, util
from interpret.utils import get_sparse_tokens_cls_feature, convert_to_str, inverse_transform_from_indices

def build_sparse_dictionary(dataloader, lit_model, device, text_transform, label_transform, num_batches, k=5, threshold=0.0001, file_path="sparse_dictionary.json"):
    sparse_dictionary = {}
    top_cls_per_feature, top_cls_mags_per_feature, top_tokens_per_feature, top_tokens_mags_per_feature, all_fids = get_sparse_tokens_cls_feature(dataloader, 
                                                                                                                                                            lit_model, 
                                                                                                                                                            device, 
                                                                                                                                                            threshold,
                                                                                                                                        num_batches=num_batches,
                                                                                                                                                  k=k)
    # lol
    for f_id in all_fids:
        print("fid:", f_id)
        tokens_from_feature = top_tokens_per_feature[f_id, :]
        str_tokens = convert_to_str(tokens_from_feature.unsqueeze(0).to(torch.int), text_transform)[0]
        print(str_tokens)
        top_cls = top_cls_per_feature[f_id]
        top_cls = inverse_transform_from_indices(top_cls, label_transform)
        sparse_dictionary[f_id.item()] = {"tokens": str_tokens, "top_classes": top_cls ,"top_cls_mags": top_cls_mags_per_feature[f_id].tolist()}
        
    with open(file_path, 'w') as f:
        json.dump(sparse_dictionary, f, indent=4)
    return sparse_dictionary
