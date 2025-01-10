import torch 
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os
import sys
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, parent_dir)
import pytorch_lightning as pl
import itertools
import pandas as pd
import json
from autoencoders.ica import ICAEncoder
from autoencoders.learned_dict import IdentityReLU, RandomDict
from autoencoders.pca import BatchedPCA, PCAEncoder
from scripts.data import get_original_datasets, print_memory_usage, get_dask_datasets, print_gpu_memory_usage, get_interpret_objs, HiddenActivation
from models.dictionary import SPINEAutoEncoder, SparseAutoEncoder, DTYPES, TiedSparseAutoEncoder
from scripts.cli import *
from torch.utils.data import DataLoader
from scripts.past_experiments.train_saenc_fast import LitDictionaryLearning
from scripts.train_dict import load_dictionary
from scripts.train_saenc import LitDictionaryLearningMemoryEfficient
from src.data.transform import Transform
from torch.nn.functional import cosine_similarity
from sentence_transformers import SentenceTransformer, util
from interpret.utils import get_chkpt_path, get_classes, initialize_cfg
from interpret.ablation import * 
from interpret.ablation_baseline import * 
from interpret.build_dict import * 
from interpret.build_dict_baseline import *
from interpret.similarity import *
from interpret.similarity_baseline import *
from interpret.stopword import *
from interpret.stopword_baseline import *
from interpret.experiment import *
from models.dict_att_pretrained import load_plm_icd





def get_top_f_top_cls(dataloader, model : LitDictionaryLearning, device, n_batches=10, quantile=0.95, path="figs/surgical_ablation_drops.json"):
    i = 0
    iterator = iter(dataloader)
    if n_batches == None:
        n_batches = len(dataloader)
    
    # Initialize the class_feature_map
    class_feature_map = {}
    
    while i < n_batches:  
        batch = next(iterator)
        tokens, targets, attn_mask = batch.data, batch.targets, batch.attention_mask
        b,c,t = tokens.shape
        
        for note in range(b):
            note_tokens = tokens[note].unsqueeze(0)
            note_targets = targets[note].unsqueeze(0)
            note_attn_mask = attn_mask[note].unsqueeze(0)
            
            # Forward pass
            og_hidden_out = model.lm.get_hidden_output(note_tokens.to(device), note_attn_mask.to(device))
            og_hidden_out = og_hidden_out.view(1,c*t,-1)
            with torch.no_grad():
                og_pred = torch.sigmoid(model.lm.get_reconstructed_logits(og_hidden_out))
            og_top_softmax, top_cls_idx = og_pred.max(dim=1)
            
            # Get attention and relevant tokens
            label_attn = model.lm.attention.attn.detach()
            token_attn_top_cls = label_attn.squeeze()[top_cls_idx]
            threshold = torch.quantile(token_attn_top_cls, quantile, dim=1)
            relevant_tokens = token_attn_top_cls >= threshold
            relevant_tokens = torch.nonzero(relevant_tokens.view(-1))

            # Get feature activations
            loss, x_reconstruct, f_acts, l2_loss, l1_loss = model.dictionary(og_hidden_out.squeeze())
            f_acts = f_acts.squeeze()
            
            # Get the class index as a regular Python integer
            cls_idx = top_cls_idx.item()
            
            # Initialize the list for this class if it doesn't exist
            if cls_idx not in class_feature_map:
                class_feature_map[cls_idx] = []

            most_relevant_f_acts = f_acts[relevant_tokens.squeeze()].squeeze()
            most_relevant_fids = torch.nonzero(most_relevant_f_acts.max(dim=0).values).squeeze()
            
            p_most_relevant_to_cls = None
            curr_max_drop = -2
            max_fid = None
            max_f_act = None
            
            if most_relevant_fids.numel() > 0:
                if len(most_relevant_fids.shape) < 1:
                    most_relevant_fids = most_relevant_fids.unsqueeze(0)
                    
                for fid in most_relevant_fids:
                    f_vec = model.dictionary.get_dictionary_value(fid)
                    f_ablated_hidden_out = og_hidden_out  # Don't clone, match original
                    f_ablated_hidden_out[:,relevant_tokens.squeeze()] -= most_relevant_f_acts[:,fid].view(-1,1) * f_vec
                    f_ablated_probs = torch.sigmoid(model.lm.get_reconstructed_logits(f_ablated_hidden_out))
                    f_ablated_diff = og_pred - f_ablated_probs
                    
                    if f_ablated_diff[0,top_cls_idx] > curr_max_drop:
                        # print(f"New max drop: {f_ablated_diff[0,top_cls_idx].item()}, Previous: {curr_max_drop}")
                        curr_max_drop = f_ablated_diff[0,top_cls_idx].item()
                        p_most_relevant_to_cls = f_ablated_diff
                        max_fid = fid.item()
                        max_f_act = most_relevant_f_acts[:,fid].max().item()

                # Only append after finding the maximum
                if p_most_relevant_to_cls is not None:
                    feature_info = {
                        'fid': max_fid,
                        'f_act': max_f_act,
                        'curr_max_drop': curr_max_drop
                    }
                    class_feature_map[cls_idx].append(feature_info)
                    print(f"Added feature info for class {cls_idx}: {feature_info}")

            print(f"Processed note {len(class_feature_map[cls_idx])} for class {cls_idx}")
        
        i += 1

    # Save the class feature map
    with open(path, 'w') as f:
        json.dump({"class_feature_map": class_feature_map}, f, indent=4)
    
    return class_feature_map



gpu = 3

cfg = {
      "seed": 49,
      "batch_size": 8192,
      "buffer_mult": 384,
      "lr": 1e-4,
      "num_tokens": int(2e9),
      "l1_coeff": 3e-4,
      "beta1": 0.9,
      "beta2": 0.99,
      "dict_mult": 8,
      "seq_len": 128,
      "d_mlp": 768,
      "enc_dtype":"fp32",
      "remove_rare_dir": False,
      "gpu": gpu,
      "n_classes": 3681,
      "asl_coeff": 1,
      "psl_coeff": 1,
      "reconstruction_loss_coeff": 1,
      "chunk_size": 128
      }

dataset = "mimiciii_clean"
# L1
num_classes = get_classes(dataset)
baseline = "SPINE"
chkpt_path = get_chkpt_path(dataset, baseline)
cfg["dict_mult"] = 8
device = torch.device(f"cuda:{gpu}" if torch.cuda.is_available() else "cpu")
# lit_model = LitDictionaryLearning.load_from_checkpoint(chkpt_path, 
#                                                 cfg=cfg, 
#                                                 plm_path="RoBERTa-base-PM-M3-Voc-hf", 
#                                                 n_classes=num_classes, 
#                                                 dataset=dataset,
#                                                 type=baseline,
#                                                 map_location=device)
lit_model = LitDictionaryLearningMemoryEfficient.load_from_checkpoint(chkpt_path, 
                                                       cfg=cfg, 
                                                       plm_path="RoBERTa-base-PM-M3-Voc-hf", 
                                                       n_classes=num_classes, 
                                                       dataset=dataset,
                                                       type=baseline,
                                                       map_location=device)


test_loader, text_encoder, label_transform, text_transform = get_interpret_objs(dataset)
get_top_f_top_cls(test_loader, lit_model, device, n_batches=200, quantile= 0.95, path="figs/spine_ablation_cls_maps.json")