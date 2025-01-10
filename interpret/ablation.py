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
from scripts.data import print_memory_usage, get_dask_datasets, print_gpu_memory_usage, get_interpret_objs, HiddenActivation
from models.dictionary import SPINEAutoEncoder, SparseAutoEncoder, DTYPES, TiedSparseAutoEncoder
from scripts.cli import *
from torch.utils.data import DataLoader
from scripts.past_experiments.train_saenc_fast import LitDictionaryLearning
from src.data.transform import Transform
from torch.nn.functional import cosine_similarity
from sentence_transformers import SentenceTransformer, util
from interpret.utils import get_f_acts_activated, get_quantile_large



# want to get probability drops of not the ground truth classes for each note
def get_note_avg_other_probability_drops(dataloader, model : LitDictionaryLearning, device, n_batches=10, quantile= 0.95):
    i = 0
    sum = 0
    iterator = iter(dataloader)
    if n_batches == None:
        n_batches = len(dataloader) # use all if None

    # running sum 
    n = 0
    
    p_delta_laat_not_targets = 0 
    p_delta_dictionary_not_targets = 0
    p_delta_top_cls_drop_laat = 0
    p_delta_top_cls_drop_dict = 0
    total_notes = 0
    while i < n_batches:  
        batch = next(iterator)
        tokens, targets, attn_mask = batch.data, batch.targets, batch.attention_mask
        b,c,t = tokens.shape
        for note in range(b):
            note_tokens = tokens[note].unsqueeze(0)
            note_targets = targets[note].unsqueeze(0)
            
            note_attn_mask = attn_mask[note].unsqueeze(0)
            # fwd pass, only get ground truth classes
            og_pred = None
            og_hidden_out = model.lm.get_hidden_output(note_tokens.to(device), note_attn_mask.to(device))
            og_hidden_out = og_hidden_out.view(1,c*t,-1)
            with torch.no_grad():
                og_pred = note_targets.to(device) * torch.sigmoid(model.lm.get_reconstructed_logits(og_hidden_out))
            og_top_softmax, top_cls_idx = og_pred.max(dim=1) # get back the top class for each example, will do top k later.
            
            not_note_targets = ~note_targets.bool() 
            # not_note_targets[:,top_cls_idx] = 0 # set the top class to 0, to ignore

            # all_og_probabilities.append(og_top_softmax.detach().cpu())
            # get attn
            label_attn = model.lm.attention.attn.detach()
            # top_cls_attn= top_cls.unsqueeze(1).unsqueeze(2).expand(-1,-1, label_attn.shape[2])
            
            token_attn_top_cls = label_attn.squeeze()[top_cls_idx]
            # print("top cls attn shape")
            # print(token_attn_top_cls.shape)
            threshold = torch.quantile(token_attn_top_cls, quantile, dim=1)
            # print("threshold:", threshold.shape)
            not_relevant_tokens = token_attn_top_cls < threshold
            token_ablated_h_out = not_relevant_tokens.view(1,c*t,1) * og_hidden_out # keep only not_relevant_tokens
            
            p_ablated = torch.sigmoid(model.lm.get_reconstructed_logits(token_ablated_h_out))
            p_delta_top_cls_drop_laat += (og_pred - p_ablated)[:,top_cls_idx].item()
            delta_p_not_targets = not_note_targets.to(p_ablated.device) * (og_pred - p_ablated).abs()
            p_delta_laat_not_targets += delta_p_not_targets.sum().item()

       
        
            # get the most relevant tokens and get their f acts
            relevant_tokens = token_attn_top_cls >= threshold
        
            relevant_tokens = torch.nonzero(relevant_tokens.view(-1))
       
      
            loss, x_reconstruct, f_acts, l2_loss, l1_loss = model.dictionary(og_hidden_out.squeeze()) #
        
            # print("f_acts", f_acts.shape)
            f_acts = f_acts.squeeze()            
            # get the f_id that corresponds to the top cls, specifically the f_ids that are activated for those specific tokens
            most_relevant_f_acts = f_acts[relevant_tokens.squeeze()].squeeze() # should be relevant tokens x f
            # print("most_relevant_f_acts:", most_relevant_f_acts.shape)
            most_relevant_fids = torch.nonzero(most_relevant_f_acts.max(dim=0).values).squeeze() # none-zero are the most relevant f_ids
            p_most_relevant_to_cls = None
            curr_max_drop = 0
            for fid in most_relevant_fids:
                # only ablate the hidden outs of the most relevant tokens
                # print("fid", fid.shape)
                f_vec = model.dictionary.get_dictionary_value(fid)
                f_ablated_hidden_out = og_hidden_out
                # print("f_ablated_hidden_out:", f_ablated_hidden_out.shape)
                # 1 x c*t x h
                f_ablated_hidden_out[:,relevant_tokens.squeeze()] -= most_relevant_f_acts[:,fid].view(-1,1) * f_vec

                f_ablated_probs = torch.sigmoid(model.lm.get_reconstructed_logits(f_ablated_hidden_out))
                f_ablated_diff = og_pred - f_ablated_probs
                if f_ablated_diff[0,top_cls_idx] > curr_max_drop:
                    curr_max_drop = f_ablated_diff[0,top_cls_idx]
                    p_most_relevant_to_cls = f_ablated_diff

            p_delta_top_cls_drop_dict += p_most_relevant_to_cls[0,top_cls_idx].item()

            deltas_not_targets_f_ablated = not_note_targets.to(p_most_relevant_to_cls.device) * p_most_relevant_to_cls.abs()
            p_delta_dictionary_not_targets += deltas_not_targets_f_ablated.sum().item()
            
            total_notes+=1
            print("Total Notes:", total_notes)
        
        i+=1 
        # print(i)
    print("p_delta_laat_top-cls", p_delta_top_cls_drop_laat / total_notes)
    print("p_delta_dict_top-cls", p_delta_top_cls_drop_dict / total_notes)
    p_delta_laat_not_targets = p_delta_laat_not_targets / total_notes
    p_delta_dictionary_not_targets = p_delta_dictionary_not_targets / total_notes
    print("p_delta_laat_not_targets", p_delta_laat_not_targets)
    print("p_delta_dictionary_not_targets", p_delta_dictionary_not_targets)
    p_delta_top_cls_drop_dict = p_delta_top_cls_drop_dict / total_notes
    p_delta_top_cls_drop_laat = p_delta_top_cls_drop_laat / total_notes
    return p_delta_laat_not_targets, p_delta_dictionary_not_targets, p_delta_top_cls_drop_laat, p_delta_top_cls_drop_dict


def get_various_ablation_drops(dataloader, model : LitDictionaryLearning, device, n_batches=10, quantile= 0.95, path="figs/surgical_ablation_drops.json"):
    i = 0
    iterator = iter(dataloader)
    if n_batches == None:
        n_batches = len(dataloader) # use all if None
    
    p_delta_ablate_all = 0
    p_delta_laat_not_targets_ablate_all = 0 

    p_delta_ablate_half = 0
    p_delta_laat_not_targets_ablate_half = 0

    p_delta_ablate_half_then_f_ablate = 0
    p_delta_laat_not_targets_ablate_half_then_f_ablate = 0
    # 
    p_delta_ablate_all_f_ablate = 0
    p_delta_laat_not_targets_ablate_all_f_ablate = 0
    total_notes = 0
    while i < n_batches:  
        batch = next(iterator)
        tokens, targets, attn_mask = batch.data, batch.targets, batch.attention_mask
        b,c,t = tokens.shape
        for note in range(b):
            note_tokens = tokens[note].unsqueeze(0)
            note_targets = targets[note].unsqueeze(0)
            note_attn_mask = attn_mask[note].unsqueeze(0)
            not_note_targets = ~note_targets.bool() 
            # fwd pass, only get ground truth classes
            og_pred = None
            og_hidden_out = model.lm.get_hidden_output(note_tokens.to(device), note_attn_mask.to(device))
            og_hidden_out = og_hidden_out.view(1,c*t,-1)
            with torch.no_grad():
                og_pred = note_targets.to(device) * torch.sigmoid(model.lm.get_reconstructed_logits(og_hidden_out))
            og_top_softmax, top_cls_idx = og_pred.max(dim=1) # get back the top class for each example, will do top k later.
            
            # all_og_probabilities.append(og_top_softmax.detach().cpu())
            # get attn
            label_attn = model.lm.attention.attn.detach()
            # top_cls_attn= top_cls.unsqueeze(1).unsqueeze(2).expand(-1,-1, label_attn.shape[2])
            
            token_attn_top_cls = label_attn.squeeze()[top_cls_idx]
            # get the most relevant tokens 
            threshold = torch.quantile(token_attn_top_cls, quantile, dim=1)
            relevant_tokens = token_attn_top_cls >= threshold
            # print("relevant tokens:")
            # print(relevant_tokens.shape)
            relevant_tokens = torch.nonzero(relevant_tokens.view(-1))
            # print(relevant_tokens.shape)
            # print(relevant_tokens)

            # Ablate all of the most relevant tokens, and get the drop in probability
            not_relevant_tokens = token_attn_top_cls < threshold
            token_ablated_h_out = not_relevant_tokens.view(1,c*t,1).to(device) * og_hidden_out # keep only not_relevant_tokens
            p_ablated = torch.sigmoid(model.lm.get_reconstructed_logits(token_ablated_h_out))
            p_delta_ablate_all += (og_pred - p_ablated)[:,top_cls_idx].item()
            delta_p_not_targets = not_note_targets.to(p_ablated.device) * (og_pred - p_ablated).abs()
            p_delta_laat_not_targets_ablate_all += delta_p_not_targets.sum().item()

            # ablate only half the most relevant tokens and get the drop in probability
            total_relevant_tokens = relevant_tokens.shape[0]
            half = total_relevant_tokens // 2
            half_relevant_tokens = torch.randperm(total_relevant_tokens)[:half] # relevant_tokens[:relevant_tokens.shape[0]//2]
            ablate_half_tokens = relevant_tokens[half_relevant_tokens]
            not_relevant_tokens = torch.ones(og_hidden_out.shape[1]).bool()
            not_relevant_tokens[ablate_half_tokens] = False # ablate only half the tokens
            token_ablated_h_out = not_relevant_tokens.view(1,c*t,1).to(device) * og_hidden_out # keep only not_relevant_tokens
            p_ablated_half = torch.sigmoid(model.lm.get_reconstructed_logits(token_ablated_h_out))
            p_delta_ablate_half += (og_pred - p_ablated_half)[:,top_cls_idx].item()
            delta_p_not_targets = not_note_targets.to(p_ablated_half.device) * (og_pred - p_ablated_half).abs()
            p_delta_laat_not_targets_ablate_half += delta_p_not_targets.sum().item()

            # get all of the f_ids activated
            loss, x_reconstruct, f_acts, l2_loss, l1_loss = model.dictionary(og_hidden_out.squeeze()) #
            f_acts = f_acts.squeeze()
            
            # ablate half the most releveant tokens completely, and only ablate the features for the other half
            # not_relevant_tokens = torch.ones(og_hidden_out.shape[1]).bool()
            # not_relevant_tokens[ablate_half_tokens] = False # ablate only half the relevant tokens
            other_relevant_tokens = torch.ones(total_relevant_tokens)  # get the other indices not beinb ablated
            other_relevant_tokens[half_relevant_tokens] = 0  
            other_relevant_tokens = torch.nonzero(other_relevant_tokens).squeeze()
            other_relevant_tokens = relevant_tokens[other_relevant_tokens] # get their indices. 
            # print("Relevant Tokens:", relevant_tokens.shape)
            # print("Other f ablated Relevant Tokens:", other_relevant_tokens.shape)
            # print("Other half relevant Tokens:", ablate_half_tokens.shape)
            other_relevant_tokens = other_relevant_tokens.view(-1)
            f_acts_other = f_acts[other_relevant_tokens].squeeze() 
            most_relevant_fids = torch.nonzero(f_acts_other.max(dim=0).values).squeeze() # none-zero are the most relevant f_ids
            p_most_relevant_to_cls = None
            curr_max_drop = -2
            # print("most_relevant_fids:", most_relevant_fids.shape)
            # print(most_relevant_fids.shape)
            if most_relevant_fids.numel() > 0:
                if len(most_relevant_fids.shape) < 1:
                    most_relevant_fids = most_relevant_fids.unsqueeze(0)
                for fid in most_relevant_fids:
                    # print("fid:", fid)
                    # only ablate the hidden outs of the most relevant tokens
                    # print("fid", fid.shape)
                    f_vec = model.dictionary.get_dictionary_value(fid)
                    # print("f_ablated_hidden_out:", f_ablated_hidden_out.shape)
                    # 1 x c*t x h
                    token_ablated_h_out = not_relevant_tokens.view(1,c*t,1).to(device) * og_hidden_out # keep only not_relevant_tokens
                    token_ablated_h_out[:,other_relevant_tokens.squeeze()] -= f_acts_other[:,fid].view(-1,1) * f_vec
                    # print("f_ablated_hidden_out:", f_ablated_hidden_out.shape)
                    f_ablated_probs = torch.sigmoid(model.lm.get_reconstructed_logits(token_ablated_h_out))
                    f_ablated_diff = og_pred - f_ablated_probs
                    
                    if f_ablated_diff[0,top_cls_idx] > curr_max_drop:
                        curr_max_drop = f_ablated_diff[0,top_cls_idx]
                        # print("f_ablated_diff max:", curr_max_drop)
                        p_most_relevant_to_cls = f_ablated_diff

            # print(p_most_relevant_to_cls)
                p_delta_ablate_half_then_f_ablate += (p_most_relevant_to_cls)[:,top_cls_idx].item()
                delta_p_not_targets = not_note_targets.to(p_most_relevant_to_cls.device) * p_most_relevant_to_cls.abs()
                p_delta_laat_not_targets_ablate_half_then_f_ablate += delta_p_not_targets.sum().item()

            # relevant_note_tokens = note_tokens.view(-1)[relevant_tokens].squeeze()
            # f_vec = self.dictionary.get_dictionary_value(f_id)

            
            # print("f_acts", f_acts.shape)
            # get_f_acts_activated(note_tokens.to(device), note_attn_mask.to(device), model, device, threshold=0.001)
            
            # get the f_id that corresponds to the top cls, specifically the f_ids that are activated for those specific tokens
            most_relevant_f_acts = f_acts[relevant_tokens.squeeze()].squeeze() # should be relevant tokens x f
            print("most_relevant_f_acts:", most_relevant_f_acts.shape)
            most_relevant_fids = torch.nonzero(most_relevant_f_acts.max(dim=0).values).squeeze() # none-zero are the most relevant f_ids
            p_most_relevant_to_cls = None
            curr_max_drop = -2
            if most_relevant_fids.numel() > 0:
                if len(most_relevant_fids.shape) < 1:
                    most_relevant_fids = most_relevant_fids.unsqueeze(0)
                for fid in most_relevant_fids:
                    # only ablate the hidden outs of the most relevant tokens
                    # print("fid", fid.shape)
                    f_vec = model.dictionary.get_dictionary_value(fid)
                    f_ablated_hidden_out = og_hidden_out
                    # print("f_ablated_hidden_out:", f_ablated_hidden_out.shape)
                    # 1 x c*t x h
                    f_ablated_hidden_out[:,relevant_tokens.squeeze()] -= most_relevant_f_acts[:,fid].view(-1,1) * f_vec
                    # print("f_ablated_hidden_out:", f_ablated_hidden_out.shape)
                    f_ablated_probs = torch.sigmoid(model.lm.get_reconstructed_logits(f_ablated_hidden_out))
                    f_ablated_diff = og_pred - f_ablated_probs
                
                    if f_ablated_diff[0,top_cls_idx] > curr_max_drop:
                        curr_max_drop = f_ablated_diff[0,top_cls_idx]
                        p_most_relevant_to_cls = f_ablated_diff

                p_delta_ablate_all_f_ablate += p_most_relevant_to_cls[0,top_cls_idx].item()
                delta_p_not_targets = not_note_targets.to(p_most_relevant_to_cls.device) * p_most_relevant_to_cls.abs()
                p_delta_laat_not_targets_ablate_all_f_ablate += delta_p_not_targets.sum().item()
            # deltas_not_targets_f_ablated = not_note_targets.to(p_most_relevant_to_cls.device) * p_most_relevant_to_cls.abs()
            # p_delta_dictionary_not_targets += deltas_not_targets_f_ablated.sum().item()

            # f_acts = f_acts.view(b,c*t,-1) 
            # ablate using explicit features instead now
        
            # my_test = f_ablated_probabilites[0,top_cls[0]]
            
            total_notes+=1
            print("total_notes:", total_notes)
            # print("probs shapes")
            # print(og_top_softmax.shape)
        
        i+=1 
        # print(i)
    print("total_notes:", total_notes)
    p_delta_ablate_all /= total_notes
    p_delta_ablate_half /= total_notes
    p_delta_ablate_half_then_f_ablate /= total_notes
    p_delta_ablate_all_f_ablate /= total_notes

    p_delta_laat_not_targets_ablate_all /= total_notes
    p_delta_laat_not_targets_ablate_half /= total_notes
    p_delta_laat_not_targets_ablate_half_then_f_ablate /= total_notes
    p_delta_laat_not_targets_ablate_all_f_ablate /= total_notes
    
    metrics = {"p_delta_ablate_all": p_delta_ablate_all, 
                   "p_delta_ablate_half": p_delta_ablate_half, 
                   "p_delta_ablate_half_then_f_ablate": p_delta_ablate_half_then_f_ablate, 
                   "p_delta_ablate_all_f_ablate": p_delta_ablate_all_f_ablate, 
                   "p_delta_laat_not_targets_ablate_all": p_delta_laat_not_targets_ablate_all, 
                   "p_delta_laat_not_targets_ablate_half": p_delta_laat_not_targets_ablate_half,
                    "p_delta_laat_not_targets_ablate_half_then_f_ablate": p_delta_laat_not_targets_ablate_half_then_f_ablate, 
                    "p_delta_laat_not_targets_ablate_all_f_ablate": p_delta_laat_not_targets_ablate_all_f_ablate}

    with open(path, 'w') as f:
        json.dump(metrics, f, indent=4)
        # json.dump({"p_delta_ablate_all": p_delta_ablate_all, "p_delta_ablate_half": p_delta_ablate_half, "p_delta_ablate_half_then_f_ablate": p_delta_ablate_half_then_f_ablate, "p_delta_ablate_all_f_ablate": p_delta_ablate_all_f_ablate}, f)
    
    return metrics


def compare_all_feats_all_tokens_only(dataloader, model : LitDictionaryLearning, device, n_batches=10, quantile= 0.95, path="figs/surgical_ablation_drops.json"):
    i = 0
    iterator = iter(dataloader)
    if n_batches == None:
        n_batches = len(dataloader) # use all if None
    
    p_delta_ablate_all = 0
    p_delta_laat_not_targets_ablate_all = 0 
 
    p_delta_ablate_all_f_ablate = 0
    p_delta_laat_not_targets_ablate_all_f_ablate = 0
    total_notes = 0
    while i < n_batches:  
        batch = next(iterator)
        tokens, targets, attn_mask = batch.data, batch.targets, batch.attention_mask
        b,c,t = tokens.shape
        for note in range(b):
            note_tokens = tokens[note].unsqueeze(0)
            note_targets = targets[note].unsqueeze(0)
            note_attn_mask = attn_mask[note].unsqueeze(0)
            not_note_targets = ~note_targets.bool() 
            # fwd pass, only get ground truth classes
            og_pred = None
            og_hidden_out = model.lm.get_hidden_output(note_tokens.to(device), note_attn_mask.to(device))
            og_hidden_out = og_hidden_out.view(1,c*t,-1)
            with torch.no_grad():
                og_pred = note_targets.to(device) * torch.sigmoid(model.lm.get_reconstructed_logits(og_hidden_out))
            og_top_softmax, top_cls_idx = og_pred.max(dim=1) # get back the top class for each example, will do top k later.
            
            # all_og_probabilities.append(og_top_softmax.detach().cpu())
            # get attn
            label_attn = model.lm.attention.attn.detach()
            # top_cls_attn= top_cls.unsqueeze(1).unsqueeze(2).expand(-1,-1, label_attn.shape[2])
            
            token_attn_top_cls = label_attn.squeeze()[top_cls_idx]
            # get the most relevant tokens 
            threshold = torch.quantile(token_attn_top_cls, quantile, dim=1)
            relevant_tokens = token_attn_top_cls >= threshold
            # print("relevant tokens:")
            # print(relevant_tokens.shape)
            relevant_tokens = torch.nonzero(relevant_tokens.view(-1))
            # print(relevant_tokens.shape)
            # print(relevant_tokens)

            # Ablate all of the most relevant tokens, and get the drop in probability
            not_relevant_tokens = token_attn_top_cls < threshold
            token_ablated_h_out = not_relevant_tokens.view(1,c*t,1).to(device) * og_hidden_out # keep only not_relevant_tokens
            p_ablated = torch.sigmoid(model.lm.get_reconstructed_logits(token_ablated_h_out))
            p_delta_ablate_all += (og_pred - p_ablated)[:,top_cls_idx].item()
            delta_p_not_targets = not_note_targets.to(p_ablated.device) * (og_pred - p_ablated).abs()
            p_delta_laat_not_targets_ablate_all += delta_p_not_targets.sum().item()

            # ablate only half the most relevant tokens and get the drop in probability
         
            # get all of the f_ids activated
            loss, x_reconstruct, f_acts, l2_loss, l1_loss = model.dictionary(og_hidden_out.squeeze()) #
            f_acts = f_acts.squeeze()
            # get the f_id that corresponds to the top cls, specifically the f_ids that are activated for all tokens
            most_relevant_f_acts = f_acts.squeeze() # should be relevant tokens x f
            print("most_relevant_f_acts:", most_relevant_f_acts.shape)
            most_relevant_fids = torch.nonzero(most_relevant_f_acts.max(dim=0).values).squeeze() # none-zero are the most relevant f_ids
            
            if most_relevant_fids.numel() > 0:
                if len(most_relevant_fids.shape) < 1:
                    most_relevant_fids = most_relevant_fids.unsqueeze(0)

                p_most_relevant_to_cls = None
                curr_max_drop = -2
                for fid in most_relevant_fids:
                    # only ablate the hidden outs of the most relevant tokens
                    # print("fid", fid.shape)
                    f_vec = model.dictionary.get_dictionary_value(fid)
                    f_ablated_hidden_out = og_hidden_out
                    # print("f_ablated_hidden_out:", f_ablated_hidden_out.shape)
                    # 1 x c*t x h
                    f_ablated_hidden_out[:] -= most_relevant_f_acts[:,fid].view(-1,1) * f_vec
                    # print("f_ablated_hidden_out:", f_ablated_hidden_out.shape)
                    f_ablated_probs = torch.sigmoid(model.lm.get_reconstructed_logits(f_ablated_hidden_out))
                    f_ablated_diff = og_pred - f_ablated_probs
                
                    if f_ablated_diff[0,top_cls_idx] > curr_max_drop:
                        curr_max_drop = f_ablated_diff[0,top_cls_idx]
                        p_most_relevant_to_cls = f_ablated_diff

                p_delta_ablate_all_f_ablate += p_most_relevant_to_cls[0,top_cls_idx].item()
                delta_p_not_targets = not_note_targets.to(p_most_relevant_to_cls.device) * p_most_relevant_to_cls.abs()
                p_delta_laat_not_targets_ablate_all_f_ablate += delta_p_not_targets.sum().item()
                print("most relevant_fids", most_relevant_fids.shape, "total notes:", total_notes)
            
            total_notes+=1
            # print("total_notes:", total_notes)
            # print("probs shapes")
            # print(og_top_softmax.shape)
        
        i+=1 
        # print(i)
    print("total_notes:", total_notes)
    p_delta_ablate_all /= total_notes
    p_delta_ablate_all_f_ablate /= total_notes

    p_delta_laat_not_targets_ablate_all /= total_notes
    p_delta_laat_not_targets_ablate_all_f_ablate /= total_notes

    metrics = {"p_delta_ablate_all": p_delta_ablate_all, 
                   "p_delta_ablate_all_f_ablate": p_delta_ablate_all_f_ablate, 
                   "p_delta_laat_not_targets_ablate_all": p_delta_laat_not_targets_ablate_all, 
                    "p_delta_laat_not_targets_ablate_all_f_ablate": p_delta_laat_not_targets_ablate_all_f_ablate}
    with open(path, 'w') as f:
        json.dump(metrics, f, indent=4)
        # json.dump({"p_delta_ablate_all": p_delta_ablate_all, "p_delta_ablate_half": p_delta_ablate_half, "p_delta_ablate_half_then_f_ablate": p_delta_ablate_half_then_f_ablate, "p_delta_ablate_all_f_ablate": p_delta_ablate_all_f_ablate}, f)
    
    return metrics

# k is how many ground truth classes to consider in the average score
# return b x k tensor of logit drops of top k for each batch
def get_f_act_ablation_score(batch, model : LitDictionaryLearning, device, k = 5, threshold=0.01):
    tokens, targets, attn_mask = batch.data, batch.targets, batch.attention_mask
    batch_size, num_chunks, chunk_size = tokens.shape
  
    f_acts, f_ids_activated = get_f_acts_activated(tokens.to(device), attn_mask.to(device), model, device, threshold=threshold)
    # ablate the most activated f_ids for each batch
    cls_p_delta_aggregated = torch.zeros(targets.shape).to(device)
    # print(f_ids_activated.shape)
    for f_id in f_ids_activated:
            # element-wise multiplication are from the ground truth target class
            cls_drops =  targets.to(device) * model.get_ablated_probability_difference(tokens.to(device),
                                                                        attn_mask.to(device),
                                                                        f_acts.to(device),
                                                                            f_id).detach()
            # print("cls drops:", cls_drops.shape)
            # print("DEBUG: cls_p_delta;",cls_p_delta_aggregated.shape)
            cls_p_delta_aggregated = torch.minimum(cls_drops, cls_p_delta_aggregated) # get the most negative drops

    # only consider the top k of said classes (they should ideally make sense)
    cls_p_delta_aggregated_mag, cls_p_delta_idx = cls_p_delta_aggregated.sort() # want the most negative drops first
    cls_p_delta_aggregated_mag = cls_p_delta_aggregated_mag[:,:k]  # normalize by number of features
    # print(cls_p_delta_sum_mag)
    return cls_p_delta_aggregated_mag.mean(1).detach().cpu() # get mean drop score

def get_f_act_ablation_score_dataloader(dataloader, model, device, n_batches = 10, k = 5, threshold=0.01):
    i = 0
    sum = 0
    iterator = iter(dataloader)
    if n_batches == None:
        n_batches = len(dataloader) # use all if None

    # running sum 
    n = 0
    while i < n_batches:  
        batch = next(iterator)
        score = get_f_act_ablation_score(batch, model, device, k, threshold=threshold)
        sum+= score.sum().item()
        n+= score.shape[0]
        # print_gpu_memory_usage(i)
        i+=1 
        # print(i)
    i += 1 
    return sum / float(n) 


# let's ablate the most relevant tokens for each batch and see what happens
def get_laat_ablation_drop(model : LitDictionaryLearning, tokens, attention_mask, targets, k=3, quantile=0.99):
    cls_og = torch.sigmoid(model.lm(tokens, attention_mask)) * targets # make sure to only include the ground truth classes
    batch_size, num_chunk, chunk_size = tokens.shape
    h_out = model.lm.get_hidden_output(tokens, attention_mask)
    h_out = h_out.view(batch_size, num_chunk * chunk_size, -1)
    # ablate the most relevant tokens for each batch
    ground_truth_label_attention = targets.unsqueeze(2) * model.lm.attention.attn 
    # batch-wise quantiling because every example potentially has different attention distributions
    print(ground_truth_label_attention.shape)
    # quick workaround input tensor size issue!
    high_quantile = get_quantile_large(ground_truth_label_attention, batch_size, dim=1, quantile=quantile).to(tokens.device)
    # get all attention indices that are above the quantile
    high_quantile = ground_truth_label_attention > high_quantile.view(batch_size, 1, 1)
    not_relevant_tokens = high_quantile.sum(dim=1) <= 0 # if it is not > 0 , then it is not relevant

    # ablate the most relevant tokens for each batch by keeping only the relevant tokens
    h_out = not_relevant_tokens.view(batch_size,num_chunk * chunk_size,1) * h_out 
    cls_ablated = torch.sigmoid(model.lm.get_reconstructed_logits(h_out))

    cls_diff = cls_ablated - cls_og 
    cls_diff, cls_diff_idx = cls_diff.sort()
    return cls_diff[:,:k].mean(1).detach().cpu() # get the difference in logits
 

def get_laat_ablation_drop_dataloader(dataloader, model, device, n_batches = 10, k = 5, quantile=0.99):
    i = 0
    sum = 0
    iterator = iter(dataloader)
    if n_batches == None:
        n_batches = len(dataloader) # use all if None

    # running sum 
    n = 0
    while i < n_batches:  
        batch = next(iterator)
        tokens, targets, attn_mask = batch.data, batch.targets, batch.attention_mask
        score = get_laat_ablation_drop(model, tokens.to(device), attn_mask.to(device), targets.to(device), k, quantile=quantile)
        sum+= score.sum().item()
        n+= score.shape[0]
        # print_gpu_memory_usage(i)
        i+=1 
        # print(i)
    i += 1 
    return sum / float(n)


# input b x c x t, h_out b x c*t x d
# returns ablated token embeddings given a specific class in the label_attn
def get_ablated_tokens_of_spcfc_cls(hidden_out, label_attn, label_id, quantile):
    relevant_token_attns = label_attn[label_id]
    threshold = torch.quantile(relevant_token_attns, quantile)
    not_relevant_tokens = relevant_token_attns <= threshold
    return not_relevant_tokens.view(-1,1) * hidden_out

def get_label_ids(targets):
    return [torch.nonzero(targets[n], as_tuple=True)[0] for n in range(targets.size(0))]

def get_p_from_cls_ablation_tokens(model : LitDictionaryLearning, batch, device, quantile):
    tokens, targets, attn_mask = batch.data, batch.targets, batch.attention_mask
    hidden_out = model.lm.get_hidden_output(tokens.to(device), attn_mask.to(device))
    label_ids = get_label_ids(targets)
    batch_size, num_chunk, chunk_size = tokens.shape
    h_out = hidden_out.view(batch_size, num_chunk * chunk_size, -1)
    with torch.no_grad():
        og_preds = torch.sigmoid(model.lm.get_reconstructed_logits(h_out)) * targets.to(device)
    og_attn = model.lm.attention.attn
    # batch_cls_drops = torch.zeros(targets.shape) # so we can accumulate the max drops observed for each class
    cls_drops = []
    
    for b in range(batch_size):
        note_attn = og_attn[b]
        note_tokens = tokens[b]
        note_h_out = h_out[b]
        h_outs_ablated = []
        # get the ablation for each class in the note
        inner_batch_size = label_ids[b].shape[0]
        for c in label_ids[b]:
            note_label = c 
            ablated_tokens = get_ablated_tokens_of_spcfc_cls(note_h_out.to(device), 
                                                             note_attn, 
                                                             note_label, 
                                                             quantile)
            h_outs_ablated.append(ablated_tokens)
        
        h_outs_ablated = torch.cat(h_outs_ablated, dim=0).view(inner_batch_size, num_chunk * chunk_size, -1) # create a pseudo batch of h_outs
        ablated_preds_note = torch.sigmoid(model.lm.get_reconstructed_logits(h_outs_ablated.to(device)))
        
        ablated_preds_note = targets[b].to(device) * ablated_preds_note.min(dim=0).values
        cls_drops.append(ablated_preds_note.unsqueeze(0))
    cls_drops = torch.cat(cls_drops, dim=0)
    cls_drops = cls_drops - og_preds
    return cls_drops

def get_p_from_cls_ablation_tokens_dataloader(dataloader, model, device, n_batches = 10, quantile=0.95, k= 5):
    i = 0
    sum = 0
    iterator = iter(dataloader)
    if n_batches == None:
        n_batches = len(dataloader) # use all if None

    # running sum 
    n = 0
    while i < n_batches:  
        batch = next(iterator)
        tokens, targets, attn_mask = batch.data, batch.targets, batch.attention_mask
        cls_ablated = get_p_from_cls_ablation_tokens(model, batch, device, quantile)
        # sort the cls drops
        sorted_mag, idx = cls_ablated.sort(descending=False)
        topk_drops = sorted_mag[:,:k].mean(1).sum() # get the average of the top k drops, and sum them across the batch
        sum+=topk_drops.item()
        n += tokens.shape[0] # batch size
   
        i+=1 
    return sum / n



# def compare_all_feats_all_tokens_only_revised(dataloader, model : LitDictionaryLearning, device, n_batches=10, quantile= 0.95, path="figs/surgical_ablation_drops.json"):
#     i = 0
#     iterator = iter(dataloader)
#     if n_batches == None:
#         n_batches = len(dataloader) # use all if None
    
#     p_delta_ablate_all = 0
#     p_delta_laat_not_targets_ablate_all = 0 
 
#     p_delta_ablate_all_f_ablate = 0
#     p_delta_laat_not_targets_ablate_all_f_ablate = 0
#     total_notes = 0
#     while i < n_batches:  
#         batch = next(iterator)
#         tokens, targets, attn_mask = batch.data, batch.targets, batch.attention_mask
#         b,c,t = tokens.shape
#         for note in range(b):
#             note_tokens = tokens[note].unsqueeze(0)
#             note_targets = targets[note].unsqueeze(0)
#             note_attn_mask = attn_mask[note].unsqueeze(0)
           
#             # fwd pass, only get ground truth classes
#             og_pred = None
#             og_hidden_out = model.lm.get_hidden_output(note_tokens.to(device), note_attn_mask.to(device))
#             og_hidden_out = og_hidden_out.view(1,c*t,-1)
#             with torch.no_grad():
#                 og_pred = torch.sigmoid(model.lm.get_reconstructed_logits(og_hidden_out))
#             og_top_softmax, top_cls_idx = og_pred.max(dim=1) # get back the top class for each example, will do top k later.
            
#             # all_og_probabilities.append(og_top_softmax.detach().cpu())
#             # get attn
#             label_attn = model.lm.attention.attn.detach()
#             # top_cls_attn= top_cls.unsqueeze(1).unsqueeze(2).expand(-1,-1, label_attn.shape[2])
            
#             token_attn_top_cls = label_attn.squeeze()[top_cls_idx]
#             # get the most relevant tokens 
#             threshold = torch.quantile(token_attn_top_cls, quantile, dim=1)
#             relevant_tokens = token_attn_top_cls >= threshold
#             # print("relevant tokens:")
#             # print(relevant_tokens.shape)
#             relevant_tokens = torch.nonzero(relevant_tokens.view(-1))
#             # print(relevant_tokens.shape)
#             # print(relevant_tokens)

#             # Ablate all of the most relevant tokens, and get the drop in probability
#             not_relevant_tokens = token_attn_top_cls < threshold
#             token_ablated_h_out = not_relevant_tokens.view(1,c*t,1).to(device) * og_hidden_out # keep only not_relevant_tokens
#             p_ablated = torch.sigmoid(model.lm.get_reconstructed_logits(token_ablated_h_out))
#             p_delta_ablate_all += (og_pred - p_ablated)[:,top_cls_idx].item()
#             delta_p_not_targets = (og_pred - p_ablated).abs()
#             p_delta_laat_not_targets_ablate_all += delta_p_not_targets.sum().item()

#             # ablate only half the most relevant tokens and get the drop in probability
         
#             # get all of the f_ids activated
#             loss, x_reconstruct, f_acts, l2_loss, l1_loss = model.dictionary(og_hidden_out.squeeze()) #
#             f_acts = f_acts.squeeze()
#             # get the f_id that corresponds to the top cls, specifically the f_ids that are activated for all tokens
#             most_relevant_f_acts = f_acts.squeeze() # should be relevant tokens x f
#             print("most_relevant_f_acts:", most_relevant_f_acts.shape)
#             most_relevant_fids = torch.nonzero(most_relevant_f_acts.max(dim=0).values).squeeze() # none-zero are the most relevant f_ids
            
#             if most_relevant_fids.numel() > 0:
#                 if len(most_relevant_fids.shape) < 1:
#                     most_relevant_fids = most_relevant_fids.unsqueeze(0)

#                 p_most_relevant_to_cls = None
#                 curr_max_drop = -2
#                 for fid in most_relevant_fids:
#                     # only ablate the hidden outs of the most relevant tokens
#                     # print("fid", fid.shape)
#                     f_vec = model.dictionary.get_dictionary_value(fid)
#                     f_ablated_hidden_out = og_hidden_out
#                     # print("f_ablated_hidden_out:", f_ablated_hidden_out.shape)
#                     # 1 x c*t x h
#                     f_ablated_hidden_out[:] -= most_relevant_f_acts[:,fid].view(-1,1) * f_vec
#                     # print("f_ablated_hidden_out:", f_ablated_hidden_out.shape)
#                     f_ablated_probs = torch.sigmoid(model.lm.get_reconstructed_logits(f_ablated_hidden_out))
#                     f_ablated_diff = og_pred - f_ablated_probs
                
#                     if f_ablated_diff[0,top_cls_idx] > curr_max_drop:
#                         curr_max_drop = f_ablated_diff[0,top_cls_idx]
#                         p_most_relevant_to_cls = f_ablated_diff

#                 p_delta_ablate_all_f_ablate += p_most_relevant_to_cls[0,top_cls_idx].item()
#                 delta_p_not_targets = p_most_relevant_to_cls.abs()
#                 p_delta_laat_not_targets_ablate_all_f_ablate += delta_p_not_targets.sum().item()
#                 print("most relevant_fids", most_relevant_fids.shape, "total notes:", total_notes)
            
#             total_notes+=1
#             # print("total_notes:", total_notes)
#             # print("probs shapes")
#             # print(og_top_softmax.shape)
        
#         i+=1 
#         # print(i)
#     print("total_notes:", total_notes)
#     p_delta_ablate_all /= total_notes
#     p_delta_ablate_all_f_ablate /= total_notes

#     p_delta_laat_not_targets_ablate_all /= total_notes
#     p_delta_laat_not_targets_ablate_all_f_ablate /= total_notes

#     metrics = {"p_delta_ablate_all": p_delta_ablate_all, 
#                    "p_delta_ablate_all_f_ablate": p_delta_ablate_all_f_ablate, 
#                    "p_delta_laat_not_targets_ablate_all": p_delta_laat_not_targets_ablate_all, 
#                     "p_delta_laat_not_targets_ablate_all_f_ablate": p_delta_laat_not_targets_ablate_all_f_ablate}
#     with open(path, 'w') as f:
#         json.dump(metrics, f, indent=4)
    
#     return metrics




# def get_various_ablation_drops_revised(dataloader, model : LitDictionaryLearning, device, n_batches=10, quantile= 0.95, path="figs/surgical_ablation_drops.json"):
#     i = 0
#     iterator = iter(dataloader)
#     if n_batches == None:
#         n_batches = len(dataloader) # use all if None
    
#     p_delta_ablate_all = 0
#     p_delta_laat_not_targets_ablate_all = 0 

#     p_delta_ablate_half = 0
#     p_delta_laat_not_targets_ablate_half = 0

#     p_delta_ablate_half_then_f_ablate = 0
#     p_delta_laat_not_targets_ablate_half_then_f_ablate = 0
#     # 
#     p_delta_ablate_all_f_ablate = 0
#     p_delta_laat_not_targets_ablate_all_f_ablate = 0
#     total_notes = 0
#     while i < n_batches:  
#         batch = next(iterator)
#         tokens, targets, attn_mask = batch.data, batch.targets, batch.attention_mask
#         b,c,t = tokens.shape
#         for note in range(b):
#             note_tokens = tokens[note].unsqueeze(0)
#             note_targets = targets[note].unsqueeze(0)
#             note_attn_mask = attn_mask[note].unsqueeze(0)
#             # fwd pass, only get ground truth classes
#             og_pred = None
#             og_hidden_out = model.lm.get_hidden_output(note_tokens.to(device), note_attn_mask.to(device))
#             og_hidden_out = og_hidden_out.view(1,c*t,-1)
#             with torch.no_grad():
#                 og_pred = torch.sigmoid(model.lm.get_reconstructed_logits(og_hidden_out))
#             og_top_softmax, top_cls_idx = og_pred.max(dim=1) # get back the top class for each example, will do top k later.
            
#             # all_og_probabilities.append(og_top_softmax.detach().cpu())
#             # get attn
#             label_attn = model.lm.attention.attn.detach()
#             # top_cls_attn= top_cls.unsqueeze(1).unsqueeze(2).expand(-1,-1, label_attn.shape[2])
            
#             token_attn_top_cls = label_attn.squeeze()[top_cls_idx]
#             # get the most relevant tokens 
#             threshold = torch.quantile(token_attn_top_cls, quantile, dim=1)
#             relevant_tokens = token_attn_top_cls >= threshold
#             # print("relevant tokens:")
#             # print(relevant_tokens.shape)
#             relevant_tokens = torch.nonzero(relevant_tokens.view(-1))
#             # print(relevant_tokens.shape)
#             # print(relevant_tokens)

#             # Ablate all of the most relevant tokens, and get the drop in probability
#             not_relevant_tokens = token_attn_top_cls < threshold
#             token_ablated_h_out = not_relevant_tokens.view(1,c*t,1).to(device) * og_hidden_out # keep only not_relevant_tokens
#             p_ablated = torch.sigmoid(model.lm.get_reconstructed_logits(token_ablated_h_out))
#             p_delta_ablate_all += (og_pred - p_ablated)[:,top_cls_idx].item()
#             delta_p_not_targets = (og_pred - p_ablated).abs()
#             p_delta_laat_not_targets_ablate_all += delta_p_not_targets.sum().item()

#             # ablate only half the most relevant tokens and get the drop in probability
#             total_relevant_tokens = relevant_tokens.shape[0]
#             half = total_relevant_tokens // 2
#             half_relevant_tokens = torch.randperm(total_relevant_tokens)[:half] # relevant_tokens[:relevant_tokens.shape[0]//2]
#             ablate_half_tokens = relevant_tokens[half_relevant_tokens]
#             not_relevant_tokens = torch.ones(og_hidden_out.shape[1]).bool()
#             not_relevant_tokens[ablate_half_tokens] = False # ablate only half the tokens
#             token_ablated_h_out = not_relevant_tokens.view(1,c*t,1).to(device) * og_hidden_out # keep only not_relevant_tokens
#             p_ablated_half = torch.sigmoid(model.lm.get_reconstructed_logits(token_ablated_h_out))
#             p_delta_ablate_half += (og_pred - p_ablated_half)[:,top_cls_idx].item()
#             delta_p_not_targets = (og_pred - p_ablated_half).abs()
#             p_delta_laat_not_targets_ablate_half += delta_p_not_targets.sum().item()

#             # get all of the f_ids activated
#             loss, x_reconstruct, f_acts, l2_loss, l1_loss = model.dictionary(og_hidden_out.squeeze()) #
#             f_acts = f_acts.squeeze()
            
#             # ablate half the most releveant tokens completely, and only ablate the features for the other half
#             # not_relevant_tokens = torch.ones(og_hidden_out.shape[1]).bool()
#             # not_relevant_tokens[ablate_half_tokens] = False # ablate only half the relevant tokens
#             other_relevant_tokens = torch.ones(total_relevant_tokens)  # get the other indices not beinb ablated
#             other_relevant_tokens[half_relevant_tokens] = 0  
#             other_relevant_tokens = torch.nonzero(other_relevant_tokens).squeeze()
#             other_relevant_tokens = relevant_tokens[other_relevant_tokens] # get their indices. 
#             # print("Relevant Tokens:", relevant_tokens.shape)
#             # print("Other f ablated Relevant Tokens:", other_relevant_tokens.shape)
#             # print("Other half relevant Tokens:", ablate_half_tokens.shape)
#             other_relevant_tokens = other_relevant_tokens.view(-1)
#             f_acts_other = f_acts[other_relevant_tokens].squeeze() 
#             most_relevant_fids = torch.nonzero(f_acts_other.max(dim=0).values).squeeze() # none-zero are the most relevant f_ids
#             p_most_relevant_to_cls = None
#             curr_max_drop = -2
#             # print("most_relevant_fids:", most_relevant_fids.shape)
#             # print(most_relevant_fids.shape)
#             if most_relevant_fids.numel() > 0:
#                 if len(most_relevant_fids.shape) < 1:
#                     most_relevant_fids = most_relevant_fids.unsqueeze(0)
#                 for fid in most_relevant_fids:
#                     # print("fid:", fid)
#                     # only ablate the hidden outs of the most relevant tokens
#                     # print("fid", fid.shape)
#                     f_vec = model.dictionary.get_dictionary_value(fid)
#                     # print("f_ablated_hidden_out:", f_ablated_hidden_out.shape)
#                     # 1 x c*t x h
#                     token_ablated_h_out = not_relevant_tokens.view(1,c*t,1).to(device) * og_hidden_out # keep only not_relevant_tokens
#                     token_ablated_h_out[:,other_relevant_tokens.squeeze()] -= f_acts_other[:,fid].view(-1,1) * f_vec
#                     # print("f_ablated_hidden_out:", f_ablated_hidden_out.shape)
#                     f_ablated_probs = torch.sigmoid(model.lm.get_reconstructed_logits(token_ablated_h_out))
#                     f_ablated_diff = og_pred - f_ablated_probs
                    
#                     if f_ablated_diff[0,top_cls_idx] > curr_max_drop:
#                         curr_max_drop = f_ablated_diff[0,top_cls_idx]
#                         # print("f_ablated_diff max:", curr_max_drop)
#                         p_most_relevant_to_cls = f_ablated_diff

#             # print(p_most_relevant_to_cls)
#                 p_delta_ablate_half_then_f_ablate += (p_most_relevant_to_cls)[:,top_cls_idx].item()
#                 delta_p_not_targets = p_most_relevant_to_cls.abs()
#                 p_delta_laat_not_targets_ablate_half_then_f_ablate += delta_p_not_targets.sum().item()

#             # relevant_note_tokens = note_tokens.view(-1)[relevant_tokens].squeeze()
#             # f_vec = self.dictionary.get_dictionary_value(f_id)

            
#             # print("f_acts", f_acts.shape)
#             # get_f_acts_activated(note_tokens.to(device), note_attn_mask.to(device), model, device, threshold=0.001)
            
#             # get the f_id that corresponds to the top cls, specifically the f_ids that are activated for those specific tokens
#             most_relevant_f_acts = f_acts[relevant_tokens.squeeze()].squeeze() # should be relevant tokens x f
#             print("most_relevant_f_acts:", most_relevant_f_acts.shape)
#             most_relevant_fids = torch.nonzero(most_relevant_f_acts.max(dim=0).values).squeeze() # none-zero are the most relevant f_ids
#             p_most_relevant_to_cls = None
#             curr_max_drop = -2
#             if most_relevant_fids.numel() > 0:
#                 if len(most_relevant_fids.shape) < 1:
#                     most_relevant_fids = most_relevant_fids.unsqueeze(0)
#                 for fid in most_relevant_fids:
#                     # only ablate the hidden outs of the most relevant tokens
#                     # print("fid", fid.shape)
#                     f_vec = model.dictionary.get_dictionary_value(fid)
#                     f_ablated_hidden_out = og_hidden_out
#                     # print("f_ablated_hidden_out:", f_ablated_hidden_out.shape)
#                     # 1 x c*t x h
#                     f_ablated_hidden_out[:,relevant_tokens.squeeze()] -= most_relevant_f_acts[:,fid].view(-1,1) * f_vec
#                     # print("f_ablated_hidden_out:", f_ablated_hidden_out.shape)
#                     f_ablated_probs = torch.sigmoid(model.lm.get_reconstructed_logits(f_ablated_hidden_out))
#                     f_ablated_diff = og_pred - f_ablated_probs
                
#                     if f_ablated_diff[0,top_cls_idx] > curr_max_drop:
#                         curr_max_drop = f_ablated_diff[0,top_cls_idx]
#                         p_most_relevant_to_cls = f_ablated_diff

#                 p_delta_ablate_all_f_ablate += p_most_relevant_to_cls[0,top_cls_idx].item()
#                 delta_p_not_targets =  p_most_relevant_to_cls.abs()
#                 p_delta_laat_not_targets_ablate_all_f_ablate += delta_p_not_targets.sum().item()
#             # deltas_not_targets_f_ablated = not_note_targets.to(p_most_relevant_to_cls.device) * p_most_relevant_to_cls.abs()
#             # p_delta_dictionary_not_targets += deltas_not_targets_f_ablated.sum().item()

#             # f_acts = f_acts.view(b,c*t,-1) 
#             # ablate using explicit features instead now
        
#             # my_test = f_ablated_probabilites[0,top_cls[0]]
            
#             total_notes+=1
#             print("total_notes:", total_notes)
#             # print("probs shapes")
#             # print(og_top_softmax.shape)
        
#         i+=1 
#         # print(i)
#     print("total_notes:", total_notes)
#     p_delta_ablate_all /= total_notes
#     p_delta_ablate_half /= total_notes
#     p_delta_ablate_half_then_f_ablate /= total_notes
#     p_delta_ablate_all_f_ablate /= total_notes

#     p_delta_laat_not_targets_ablate_all /= total_notes
#     p_delta_laat_not_targets_ablate_half /= total_notes
#     p_delta_laat_not_targets_ablate_half_then_f_ablate /= total_notes
#     p_delta_laat_not_targets_ablate_all_f_ablate /= total_notes
    
#     metrics = {"p_delta_ablate_all": p_delta_ablate_all, 
#                    "p_delta_ablate_half": p_delta_ablate_half, 
#                    "p_delta_ablate_half_then_f_ablate": p_delta_ablate_half_then_f_ablate, 
#                    "p_delta_ablate_all_f_ablate": p_delta_ablate_all_f_ablate, 
#                    "p_delta_laat_not_targets_ablate_all": p_delta_laat_not_targets_ablate_all, 
#                    "p_delta_laat_not_targets_ablate_half": p_delta_laat_not_targets_ablate_half,
#                     "p_delta_laat_not_targets_ablate_half_then_f_ablate": p_delta_laat_not_targets_ablate_half_then_f_ablate, 
#                     "p_delta_laat_not_targets_ablate_all_f_ablate": p_delta_laat_not_targets_ablate_all_f_ablate}

#     with open(path, 'w') as f:
#         json.dump(metrics, f, indent=4)
    
#     return metrics


def compare_all_feats_all_tokens_only_revised(dataloader, model : LitDictionaryLearning, device, n_batches=10, quantile= 0.95, path="figs/surgical_ablation_drops.json"):
    i = 0
    iterator = iter(dataloader)
    if n_batches == None:
        n_batches = len(dataloader) # use all if None
    
    p_delta_ablate_all = 0
    p_delta_laat_not_targets_ablate_all = 0 
 
    p_delta_ablate_all_f_ablate = 0
    p_delta_laat_not_targets_ablate_all_f_ablate = 0

    total_notes = 0
    p_delta_suff_f = 0
    p_delta_laat_not_targets_suff_f = 0
    while i < n_batches:  
        batch = next(iterator)
        tokens, targets, attn_mask = batch.data, batch.targets, batch.attention_mask
        b,c,t = tokens.shape
        zeros = torch.zeros(1, c * t, 1).to(device)
        for note in range(b):
            note_tokens = tokens[note].unsqueeze(0)
            note_targets = targets[note].unsqueeze(0)
            note_attn_mask = attn_mask[note].unsqueeze(0)
            # fwd pass, only get ground truth classes
            og_pred = None
            og_hidden_out = model.lm.get_hidden_output(note_tokens.to(device), note_attn_mask.to(device))
            og_hidden_out = og_hidden_out.view(1,c*t,-1)
            with torch.no_grad():
                og_pred = torch.sigmoid(model.lm.get_reconstructed_logits(og_hidden_out))
            og_top_softmax, top_cls_idx = og_pred.max(dim=1) # get back the top class for each example, will do top k later.
            not_top_cls_idx = torch.ones(og_pred.shape).to(device)
            not_top_cls_idx[:,top_cls_idx] = 0

            # all_og_probabilities.append(og_top_softmax.detach().cpu())
            # get attn
            label_attn = model.lm.attention.attn.detach()
            # top_cls_attn= top_cls.unsqueeze(1).unsqueeze(2).expand(-1,-1, label_attn.shape[2])
            
            token_attn_top_cls = label_attn.squeeze()[top_cls_idx]
            # get the most relevant tokens 
            threshold = torch.quantile(token_attn_top_cls, quantile, dim=1)
            relevant_tokens = token_attn_top_cls >= threshold
            # print("relevant tokens:")
            # print(relevant_tokens.shape)
            relevant_tokens = torch.nonzero(relevant_tokens.view(-1))
            # print(relevant_tokens.shape)
            # print(relevant_tokens)

            # Ablate all of the most relevant tokens, and get the drop in probability
            not_relevant_tokens = token_attn_top_cls < threshold
            token_ablated_h_out = not_relevant_tokens.view(1,c*t,1).to(device) * og_hidden_out # keep only not_relevant_tokens
            p_ablated = torch.sigmoid(model.lm.get_reconstructed_logits(token_ablated_h_out))
            p_delta_ablate_all += (og_pred - p_ablated)[:,top_cls_idx].item()
            delta_p_not_targets = not_top_cls_idx  * (og_pred - p_ablated).abs()
            p_delta_laat_not_targets_ablate_all += delta_p_not_targets.sum().item()

            # ablate only half the most relevant tokens and get the drop in probability
         
            # get all of the f_ids activated
            loss, x_reconstruct, f_acts, l2_loss, l1_loss = model.dictionary(og_hidden_out.squeeze()) #
            f_acts = f_acts.squeeze()
            # get the f_id that corresponds to the top cls, specifically the f_ids that are activated for all tokens
            most_relevant_f_acts = f_acts.squeeze() # should be relevant tokens x f
            # print("most_relevant_f_acts:", most_relevant_f_acts.shape)
            most_relevant_fids = torch.nonzero(most_relevant_f_acts.max(dim=0).values).squeeze() # none-zero are the most relevant f_ids
            
            if most_relevant_fids.numel() > 0:
                if len(most_relevant_fids.shape) < 1:
                    most_relevant_fids = most_relevant_fids.unsqueeze(0)

                p_most_relevant_to_cls = None
                curr_max_drop = -2
                for fid in most_relevant_fids:
                    # only ablate the hidden outs of the most relevant tokens
                    # print("fid", fid.shape)
                    f_vec = model.dictionary.get_dictionary_value(fid)
                    f_ablated_hidden_out = og_hidden_out
                    # print("f_ablated_hidden_out:", f_ablated_hidden_out.shape)
                    # 1 x c*t x h
                    f_ablated_hidden_out[:] -= most_relevant_f_acts[:,fid].view(-1,1) * f_vec
                    # print("f_ablated_hidden_out:", f_ablated_hidden_out.shape)
                    f_ablated_probs = torch.sigmoid(model.lm.get_reconstructed_logits(f_ablated_hidden_out))
                    f_ablated_diff = og_pred - f_ablated_probs
                
                    if f_ablated_diff[0,top_cls_idx] > curr_max_drop:
                        curr_max_drop = f_ablated_diff[0,top_cls_idx]
                        p_most_relevant_to_cls = f_ablated_diff

                p_delta_ablate_all_f_ablate += p_most_relevant_to_cls[0,top_cls_idx].item()
                delta_p_not_targets = not_top_cls_idx  * p_most_relevant_to_cls.abs()
                p_delta_laat_not_targets_ablate_all_f_ablate += delta_p_not_targets.sum().item()
            


            if most_relevant_fids.numel() > 0:
                if len(most_relevant_fids.shape) < 1:
                    most_relevant_fids = most_relevant_fids.unsqueeze(0)

                p_most_relevant_to_cls = None
                curr_max_drop = 10
                for fid in most_relevant_fids:
                    # only ablate the hidden outs of the most relevant tokens
                    # print("fid", fid.shape)
                    f_vec = model.dictionary.get_dictionary_value(fid)
                    f_ablated_hidden_out = og_hidden_out * zeros
                    # print("f_ablated_hidden_out:", f_ablated_hidden_out.shape)
                    # 1 x c*t x h
                    f_ablated_hidden_out[:] += most_relevant_f_acts[:,fid].view(-1,1) * f_vec
                    # print("f_ablated_hidden_out:", f_ablated_hidden_out.shape)
                    f_ablated_probs = torch.sigmoid(model.lm.get_reconstructed_logits(f_ablated_hidden_out))
                    f_ablated_diff = og_pred - f_ablated_probs
                
                    if f_ablated_diff[0,top_cls_idx] < curr_max_drop:
                        curr_max_drop = f_ablated_diff[0,top_cls_idx]
                        p_most_relevant_to_cls = f_ablated_diff

                p_delta_suff_f += p_most_relevant_to_cls[0,top_cls_idx].item()
                delta_p_not_targets = not_top_cls_idx  * p_most_relevant_to_cls.abs()
                p_delta_laat_not_targets_suff_f += delta_p_not_targets.sum().item()

            total_notes+=1
            print("total_notes:", total_notes)
            # print("probs shapes")
            # print(og_top_softmax.shape)
        
        i+=1 
        # print(i)
    print("total_notes:", total_notes)
    p_delta_ablate_all /= total_notes
    p_delta_ablate_all_f_ablate /= total_notes
    
    p_delta_laat_not_targets_ablate_all /= total_notes
    p_delta_laat_not_targets_ablate_all_f_ablate /= total_notes

    p_delta_suff_f /= total_notes
    p_delta_laat_not_targets_suff_f /= total_notes

    metrics = {"p_delta_ablate_all": p_delta_ablate_all, 
                   "p_delta_ablate_all_f_ablate": p_delta_ablate_all_f_ablate, 
                   "p_delta_laat_not_targets_ablate_all": p_delta_laat_not_targets_ablate_all, 
                    "p_delta_laat_not_targets_ablate_all_f_ablate": p_delta_laat_not_targets_ablate_all_f_ablate,
                    "p_delta_suff_f": p_delta_suff_f,
                    "p_delta_laat_not_targets_suff_f": p_delta_laat_not_targets_suff_f}
    with open(path, 'w') as f:
        json.dump(metrics, f, indent=4)
    
    return metrics


def get_various_ablation_drops_revised(dataloader, model : LitDictionaryLearning, device, n_batches=10, quantile= 0.95, path="figs/surgical_ablation_drops.json"):
    i = 0
    iterator = iter(dataloader)
    if n_batches == None:
        n_batches = len(dataloader) # use all if None
    
    p_delta_ablate_all = 0
    p_delta_laat_not_targets_ablate_all = 0 

    p_delta_ablate_half = 0
    p_delta_laat_not_targets_ablate_half = 0

    p_delta_ablate_half_then_f_ablate = 0
    p_delta_laat_not_targets_ablate_half_then_f_ablate = 0
    # 
    p_delta_ablate_all_f_ablate = 0
    p_delta_laat_not_targets_ablate_all_f_ablate = 0

    p_delta_suff_f = 0 
    p_delta_laat_not_targets_suff_f = 0

    p_delta_suff_laat = 0 
    p_delta_laat_not_targets_suff_laat = 0

    total_notes = 0
    while i < n_batches:  
        batch = next(iterator)
        tokens, targets, attn_mask = batch.data, batch.targets, batch.attention_mask
        b,c,t = tokens.shape
        zeros = torch.zeros(1, c * t, 1).to(device)
        for note in range(b):
            note_tokens = tokens[note].unsqueeze(0)
            note_targets = targets[note].unsqueeze(0)
            note_attn_mask = attn_mask[note].unsqueeze(0)
            # fwd pass, only get ground truth classes
            og_pred = None
            og_hidden_out = model.lm.get_hidden_output(note_tokens.to(device), note_attn_mask.to(device))
            og_hidden_out = og_hidden_out.view(1,c*t,-1)
            with torch.no_grad():
                og_pred = torch.sigmoid(model.lm.get_reconstructed_logits(og_hidden_out))
            og_top_softmax, top_cls_idx = og_pred.max(dim=1) # get back the top class for each example, will do top k later.
            not_top_cls_idx = torch.ones(og_pred.shape).to(device)
            not_top_cls_idx[:,top_cls_idx] = 0

            # all_og_probabilities.append(og_top_softmax.detach().cpu())
            # get attn
            label_attn = model.lm.attention.attn.detach()
            # top_cls_attn= top_cls.unsqueeze(1).unsqueeze(2).expand(-1,-1, label_attn.shape[2])
            
            token_attn_top_cls = label_attn.squeeze()[top_cls_idx]
            # get the most relevant tokens 
            threshold = torch.quantile(token_attn_top_cls, quantile, dim=1)
            relevant_tokens = token_attn_top_cls >= threshold
            # print("relevant tokens:")
            # print(relevant_tokens.shape)
            relevant_tokens = torch.nonzero(relevant_tokens.view(-1))
            # print(relevant_tokens.shape)
            # print(relevant_tokens)

            # Ablate all of the most relevant tokens, and get the drop in probability
            # Comprehensiveness
            not_relevant_tokens = token_attn_top_cls < threshold
            token_ablated_h_out = not_relevant_tokens.view(1,c*t,1).to(device) * og_hidden_out # keep only not_relevant_tokens
            p_ablated = torch.sigmoid(model.lm.get_reconstructed_logits(token_ablated_h_out))
            p_delta_ablate_all += (og_pred - p_ablated)[:,top_cls_idx].item()
            delta_p_not_targets = (og_pred - p_ablated).abs()
            p_delta_laat_not_targets_ablate_all += (not_top_cls_idx *  delta_p_not_targets).sum().item()
            

            # SUFFICIENCY
            relevant_tokens_mask = token_attn_top_cls > threshold
            token_ablated_h_out = relevant_tokens_mask.view(1,c*t,1).to(device) * og_hidden_out # keep only not_relevant_tokens
            p_ablated = torch.sigmoid(model.lm.get_reconstructed_logits(token_ablated_h_out))
            p_delta_suff_laat += (og_pred - p_ablated)[:,top_cls_idx].item()
            delta_p_not_targets = (og_pred - p_ablated).abs()
            p_delta_laat_not_targets_suff_laat += (not_top_cls_idx * delta_p_not_targets).sum().item()

            # get all of the f_ids activated
            loss, x_reconstruct, f_acts, l2_loss, l1_loss = model.dictionary(og_hidden_out.squeeze()) #
            f_acts = f_acts.squeeze()
            
            
            # print("f_acts", f_acts.shape)
            # get_f_acts_activated(note_tokens.to(device), note_attn_mask.to(device), model, device, threshold=0.001)

            # COMPREHENSIVENESSS
            # get the f_id that corresponds to the top cls, specifically the f_ids that are activated for those specific tokens
            most_relevant_f_acts = f_acts[relevant_tokens.squeeze()].squeeze() # should be relevant tokens x f
            most_relevant_fids = torch.nonzero(most_relevant_f_acts.max(dim=0).values).squeeze() # none-zero are the most relevant f_ids
            p_most_relevant_to_cls = None
            curr_max_drop = -2
            if most_relevant_fids.numel() > 0:
                if len(most_relevant_fids.shape) < 1:
                    most_relevant_fids = most_relevant_fids.unsqueeze(0)
                for fid in most_relevant_fids:
                    # only ablate the hidden outs of the most relevant tokens
                    # print("fid", fid.shape)
                    f_vec = model.dictionary.get_dictionary_value(fid)
                    f_ablated_hidden_out = og_hidden_out
                    # print("f_ablated_hidden_out:", f_ablated_hidden_out.shape)
                    # 1 x c*t x h
                    f_ablated_hidden_out[:,relevant_tokens.squeeze()] -= most_relevant_f_acts[:,fid].view(-1,1) * f_vec
                    # print("f_ablated_hidden_out:", f_ablated_hidden_out.shape)
                    f_ablated_probs = torch.sigmoid(model.lm.get_reconstructed_logits(f_ablated_hidden_out))
                    f_ablated_diff = og_pred - f_ablated_probs
                
                    if f_ablated_diff[0,top_cls_idx] > curr_max_drop:
                        curr_max_drop = f_ablated_diff[0,top_cls_idx]
                        p_most_relevant_to_cls = f_ablated_diff

                p_delta_ablate_all_f_ablate += p_most_relevant_to_cls[0,top_cls_idx].item()
                delta_p_not_targets = p_most_relevant_to_cls.abs()
                p_delta_laat_not_targets_ablate_all_f_ablate += (not_top_cls_idx * delta_p_not_targets).sum().item()
            
            
            # SUFFICIENCY
            # get the f_id that corresponds to the top cls, specifically the f_ids that are activated for those specific tokens
            # most_relevant_f_acts = f_acts[relevant_tokens.squeeze()].squeeze() # should be relevant tokens x f
            # print("most_relevant_f_acts:", most_relevant_f_acts.shape)
            # most_relevant_fids = torch.nonzero(most_relevant_f_acts.max(dim=0).values).squeeze() # none-zero are the most relevant f_ids
            p_most_relevant_to_cls = None
            curr_max_drop = 10
            if most_relevant_fids.numel() > 0:
                if len(most_relevant_fids.shape) < 1:
                    most_relevant_fids = most_relevant_fids.unsqueeze(0)
                for fid in most_relevant_fids:
                    # only ablate the hidden outs of the most relevant tokens
                    # print("fid", fid.shape)
                    f_vec = model.dictionary.get_dictionary_value(fid)
                    # f_ablated_hidden_out = og_hidden_out
                    f_ablated_hidden_out = zeros * og_hidden_out
                    # 1 x c*t x h
                    f_ablated_hidden_out[:,relevant_tokens.squeeze()] = most_relevant_f_acts[:,fid].view(-1,1) * f_vec
                    # print("f_ablated_hidden_out:", f_ablated_hidden_out.shape)
                    f_ablated_probs = torch.sigmoid(model.lm.get_reconstructed_logits(f_ablated_hidden_out))
                    f_ablated_diff = og_pred - f_ablated_probs

                    if f_ablated_diff[0,top_cls_idx] < curr_max_drop:
                        curr_max_drop = f_ablated_diff[0,top_cls_idx]
                        p_most_relevant_to_cls = f_ablated_diff

                p_delta_suff_f += p_most_relevant_to_cls[0,top_cls_idx].item()
                delta_p_not_targets = p_most_relevant_to_cls.abs()
                p_delta_laat_not_targets_suff_f += (not_top_cls_idx * delta_p_not_targets).sum().item()

            total_notes+=1
            print("total_notes:", total_notes)
            # print("probs shapes")
            # print(og_top_softmax.shape)
        
        i+=1 
        # print(i)
    print("total_notes:", total_notes)
    p_delta_ablate_all /= total_notes
    p_delta_ablate_half /= total_notes
    p_delta_ablate_half_then_f_ablate /= total_notes
    p_delta_ablate_all_f_ablate /= total_notes

    p_delta_laat_not_targets_ablate_all /= total_notes
    p_delta_laat_not_targets_ablate_half /= total_notes
    p_delta_laat_not_targets_ablate_half_then_f_ablate /= total_notes
    p_delta_laat_not_targets_ablate_all_f_ablate /= total_notes
    
    p_delta_suff_laat /= total_notes
    p_delta_laat_not_targets_suff_laat /= total_notes
    p_delta_suff_f /= total_notes
    p_delta_laat_not_targets_suff_f /= total_notes

    metrics = {"p_delta_ablate_all": p_delta_ablate_all, 
                   "p_delta_ablate_half": p_delta_ablate_half, 
                   "p_delta_ablate_half_then_f_ablate": p_delta_ablate_half_then_f_ablate, 
                   "p_delta_ablate_all_f_ablate": p_delta_ablate_all_f_ablate, 
                   "p_delta_laat_not_targets_ablate_all": p_delta_laat_not_targets_ablate_all, 
                   "p_delta_laat_not_targets_ablate_half": p_delta_laat_not_targets_ablate_half,
                    "p_delta_laat_not_targets_ablate_half_then_f_ablate": p_delta_laat_not_targets_ablate_half_then_f_ablate, 
                    "p_delta_laat_not_targets_ablate_all_f_ablate": p_delta_laat_not_targets_ablate_all_f_ablate,
                    "p_delta_suff_laat": p_delta_suff_laat,
                    "p_delta_laat_not_targets_suff_laat": p_delta_laat_not_targets_suff_laat,
                    "p_delta_suff_f": p_delta_suff_f,
                    "p_delta_laat_not_targets_suff_f": p_delta_laat_not_targets_suff_f,
                    "total_notes": total_notes}

    with open(path, 'w') as f:
        json.dump(metrics, f, indent=4)
    
    return metrics