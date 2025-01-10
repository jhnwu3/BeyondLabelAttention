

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
from models.dictionary import SPINEAutoEncoder, SparseAutoEncoder, DTYPES, SparseAutoEncoderGG, TiedSparseAutoEncoder
from scripts.cli import *
from torch.utils.data import DataLoader
from scripts.past_experiments.train_saenc_fast import LitDictionaryLearning
from src.data.transform import Transform
from torch.nn.functional import cosine_similarity
from sentence_transformers import SentenceTransformer, util


def get_classes(dataset="mimiciii_clean"):
    n_classes = {"mimiciii_clean" : 3681, "mimiciv_icd9": 6150, "mimiciv_icd10" : 7942}
    return n_classes[dataset]

def highest_activated_feature(feature_acts):
    return torch.argmax(torch.max(feature_acts, dim=0).values)

def convert_str_to_indices(str_tokens, text_transform : Transform):
    return text_transform.tokenizer.batch_transform(str_tokens)

def convert_to_str(tokens, text_transform : Transform):
    return [text_transform.tokenizer.batch_decode(token_chunk) for token_chunk in tokens]

def list_flatten(nested_list):
    return [x for y in nested_list for x in y]

def batchify(tokens):
    b,c,t = tokens.shape
    return tokens.reshape(b*c, t)

def make_token_df(tokens, text_transform : Transform, len_prefix=5, len_suffix=1):
    if len(tokens.shape) == 3:
        tokens = batchify(tokens)
    # print(tokens.shape)
    # print(tokens)
    str_tokens = convert_to_str(tokens, text_transform)
    unique_token = [[f"{s}/{i}" for i, s in enumerate(str_tok)] for str_tok in str_tokens]
    # print(str_tokens)
    # print(len(str_tokens))
    context = []
    batch = []
    pos = []
    label = []
    for b in range(tokens.shape[0]):
        # context.append([])
        # batch.append([])
        # pos.append([])
        # label.append([])
        for p in range(tokens.shape[1]):
            prefix = "".join(str_tokens[b][max(0, p-len_prefix):p])
            if p==tokens.shape[1]-1:
                suffix = ""
            else:
                suffix = "".join(str_tokens[b][p+1:min(tokens.shape[1]-1, p+1+len_suffix)])
            current = str_tokens[b][p]
            context.append(f"{prefix}|{current}|{suffix}")
            batch.append(b)
            pos.append(p)
            label.append(f"{b}/{p}")
    return pd.DataFrame(dict(
        str_tokens=list_flatten(str_tokens),
        position_of_token=list_flatten(unique_token),
        context=context,
        batch=batch,
        pos=pos,
        label=label,
    ))


SPACE = "·"
NEWLINE="↩"
TAB = "→"
def get_pair_human_interpret(tokens, feature_acts,f_id, text_transform, lm, k=3):
    
    # get top k words from feature. For whatever reason, pad tokens are not masked.
    token_in_f_hidden_outs = lm.get_hidden_output(input_ids = tokens) # for now we do hidden_outs, may switch to word embeddings later, depending on what we see.
    tokens_not_f_hidden_outs = lm.get_hidden_output(input_ids = tokens) 
    token_df = make_token_df(tokens, text_transform, len_prefix=3, len_suffix=3)
    fdf = make_feature_df(token_df, feature_acts.detach(), f_id)
    top_tokens_in_features = fdf.sort_values("feature", ascending=False).head(20)["token_id"]
    top_k_tokens_in_features = top_tokens_in_features.iloc[:k]
    # get word not from feature
    tokens = tokens.view(-1)
    random_index = torch.randint(0, tokens.shape[0], (1,)).item()
    token_not_feature = tokens[random_index]

    while token_not_feature in top_tokens_in_features:
        random_index = torch.randint(0, tokens.shape[0], (1,)).item()
        token_not_feature = tokens[random_index]

    return (top_k_tokens_in_features.tolist(), token_in_f_hidden_outs) , (token_not_feature, tokens_not_f_hidden_outs)

def make_feature_df(token_df, feature_acts, feature_id):
    token_df["feature"] = feature_acts[:, feature_id].cpu().numpy()
    return token_df

def get_f_acts_activated(tokens, attn_mask, model : LitDictionaryLearning, device, threshold=0.1):
    b,c,t = tokens.shape
    f_acts = model.get_feature_activations(tokens.to(device), attn_mask.to(device)).detach()
    # f_acts = f_acts.reshape(b, c*t, -1)
    # find most highly activated across a dimension
    f_ids_activated = f_acts.max(dim=0).values > threshold
    # print(f_ids_activated.shape)
    f_ids_activated = torch.nonzero(f_ids_activated) 
    # print(f_ids_activated)
    return f_acts.detach(), f_ids_activated.detach()


def compare_top_cls_across_feature_ids(curr_cls, new_cls, curr_mag, new_mag, k):
    compare_cls = torch.cat([curr_cls, new_cls], dim=1)
    compare_mag = torch.cat([curr_mag, new_mag], dim=1)
    compare_mag, compare_idx = compare_mag.sort(descending=False,dim=1) # want most negative values first.
    curr_mag = compare_mag[:,:k]
    curr_cls = torch.gather(compare_cls, dim=1, index=compare_idx)
    curr_cls = curr_cls[:,:k]
    return curr_cls, curr_mag


def get_top_tokens_mag_across_feature_id(f_acts, tokens, f_id, k):
    f_acts_mag, f_acts_idx = f_acts[:,f_id].view(-1).sort(descending=True) # sort in descending order
    # assert b == f_acts_idx.view(-1).shape[0]
    f_acts_idx = f_acts_idx.view(-1)[:k] # flatten
    return tokens.view(-1)[f_acts_idx], f_acts_mag[:k] # return the top k tokens and their respective magnitudes

def get_top_tokens_mag_across_feature_ids(f_acts, tokens, k):
    top_tokens_across_feature_ids = torch.zeros(f_acts.shape[1], k).to(tokens.device)
    top_mags_across_feature_ids = torch.zeros(f_acts.shape[1], k).to(tokens.device)
    for f_id in range(f_acts.shape[1]):
        top_tokens, mags = get_top_tokens_mag_across_feature_id(f_acts, tokens, f_id, k)
        top_tokens_across_feature_ids[f_id] = top_tokens
        top_mags_across_feature_ids[f_id] = mags
    return top_tokens_across_feature_ids, top_mags_across_feature_ids

def compare_top_tokens_across_feature_ids(curr_tokens, new_tokens, curr_mag, new_mag, k):
    compare_tokens = torch.cat([curr_tokens, new_tokens], dim=1)
    compare_mag = torch.cat([curr_mag, new_mag], dim=1)
    compare_mag, compare_idx = compare_mag.sort(descending=True,dim=1)
    # print("DEBUG compare_mag:", compare_mag.shape)
    # print("DEBUG compare_idx:", compare_idx.shape)
    curr_mag = compare_mag[:,:k]
    # print("DEBUG curr_mag:", curr_mag.shape)
    curr_tokens = torch.gather(compare_tokens, dim=1, index=compare_idx)
    # print("DEBUG curr_tokens:", curr_tokens.shape)
    curr_tokens = curr_tokens[:,:k]
    # print("DEBUG curr_tokens:", curr_tokens.shape)
    return curr_tokens, curr_mag

def inverse_transform_from_indices(indices : torch.Tensor, label_transform):
    return [label_transform.index2target[int(i)] for i in indices]

def get_quantile_large(values, batch_size, dim, quantile):
    high_quantile = 0
    if values.shape[1] * values.shape[2] > 4000 * 4000:
        high_quantile = torch.from_numpy(np.quantile(values.reshape(batch_size,-1).cpu().numpy(),quantile, axis = dim)).to(values.device)
    else:
        high_quantile = torch.quantile(values.reshape(batch_size,-1), quantile, dim = dim)
    return high_quantile


# Use pre-existing dataloader to return a list of features
def get_tokens_feature_acts(dataloader, model, device, n_batches = None):
    all_f_acts = []
    all_tokens = []
    if n_batches == None:
        n_batches = len(dataloader)
    iterator = iter(dataloader)
    print(n_batches)
    i = 0
    while i < n_batches:  
        batch = next(iterator)
        tokens, targets, attn_mask = batch.data, batch.targets, batch.attention_mask
        b,c,t = tokens.shape
        feature_acts = model.get_feature_activations(tokens.to(device), attn_mask.to(device)).detach().cpu()
        all_tokens.append(tokens.reshape(b*c, t))
        all_f_acts.append(feature_acts)
        # print_gpu_memory_usage(i)
        i+=1 
    return torch.cat(all_tokens, dim=0), torch.cat(all_f_acts, dim=0)

def get_tokens_from_feature(f_acts, tokens, f_id, k= 5):
    # tokens, hidden_embeddings = filter_pad(tokens, hidden_embeddings) # check later
    f_acts_mag, f_acts_idx = f_acts[:,f_id].view(-1).sort(descending=True) # sort in descending order
    # assert b == f_acts_idx.view(-1).shape[0]
    f_acts_idx = f_acts_idx.view(-1)[:k] # flatten
    return tokens.view(-1)[f_acts_idx] # return the indices of the top k tokens

def get_top_attention_labels(tokens, attn_mask, lit_model : LitDictionaryLearning, quantile):
    b,c,t = tokens.shape
    with torch.no_grad():
        lit_model.lm(tokens, attention_mask=attn_mask) # fwd pass
    attn = lit_model.lm.attention.attn # get attention
    max_attn_scores = attn.max(dim=2).values # max attn per label across all tokens (dim2)
    print(max_attn_scores.shape)
    high_quantile = get_quantile_large(lit_model.lm.attention.attn, b, dim=1, quantile=quantile) #  high_quantile = threshold * torch.ones(b).to(tokens.device) #
    selected_labels = max_attn_scores > high_quantile.unsqueeze(1) # if max attn score is greater than quantile, then it is a top label
    batch, selected_labels = torch.t(torch.nonzero(selected_labels))
    selected_labels = torch.unique(selected_labels)
    return selected_labels

# returns a tensor of b x k x y where y is the number of classes, k is the number of tokens of that attention label, and b is the number of batches
def get_topk_tokens_attention_slow(tokens, attn_mask, lit_model : LitDictionaryLearning, k):
    b,c,t = tokens.shape
    with torch.no_grad():
        lit_model.lm(tokens, attention_mask=attn_mask) # fwd pass
    attn = lit_model.lm.attention.attn # get attention
    b, y, ct = attn.shape
    # print(tokens.shape)
    # print(attn.shape)
    topk_attn_indx = torch.zeros(y,k).to(tokens.device)
    topk_attn_mag = torch.zeros(y,k).to(tokens.device)
    selected_tokens = torch.zeros(y,k).to(tokens.device)
    for i in range(b):
        attn_i = attn[i,:,:]
        tokens_i = tokens[i,:,:]
        topk_attn_i_mag, topk_attn_i_idx = attn_i.sort(descending=True, dim=1) # sort attn scores in descending order
        topk_tokens_i = tokens_i.view(-1)[topk_attn_i_idx[:,:k]] # get top k tokens per label
        topk_attn_i_mag = topk_attn_i_mag[:,:k] # get top k attn scores

        compare_topk_attn_mag = torch.cat([topk_attn_mag, topk_attn_i_mag], dim=1)
   
        compare_tokens = torch.cat([selected_tokens, topk_tokens_i], dim=1)

        sorted_attn_mag, sorted_attn_indx = compare_topk_attn_mag.sort(descending=True, dim=1) # sort attn scores in descending order
        selected_tokens = torch.gather(compare_tokens, 1, sorted_attn_indx) # sort tokens per label
        selected_tokens = selected_tokens[:,:k]
        topk_attn_mag = sorted_attn_mag[:,:k] # get top k attn scores
    # print(topk_attn_indx.shape)
    # print("DEBUG")
    # print(topk_attn_indx.shape)
    # print(topk_attn_indx)
    
    # print(selected_tokens.shape)
    return selected_tokens.detach().cpu(), topk_attn_mag.detach().cpu()

def get_topk_tokens_attn_across_batches(dataloader, lit_model : LitDictionaryLearning, device, num_batches=10, k=5, n_classes=3681):
    iterator = iter(dataloader)
    i = 0
    current_attn_mags = torch.zeros(n_classes, k)
    curr_tokens = torch.zeros(n_classes, k)
    if num_batches == None:
        num_batches = len(dataloader)
    while i < num_batches:  
        batch = next(iterator)
        tokens, targets, attn_mask = batch.data, batch.targets, batch.attention_mask
        b,c,t = tokens.shape
        # add 4 to account for duplicates
        torch.cuda.empty_cache()
        selected_tokens, topk_attn_mag = get_topk_tokens_attention_slow(tokens.to(device), attn_mask.to(device), lit_model, k=k + 4)
        # print("Selected Tokens:", selected_tokens[3])
        # print("DEBUG IN TOPK:",selected_tokens[3])
        # print(selected_tokens.shape)
        compare_attn_mags = torch.cat([current_attn_mags, topk_attn_mag], dim=1)
        compare_tokens = torch.cat([curr_tokens, selected_tokens], dim=1)
    
        sorted_attn_mag, sorted_attn_indx = compare_attn_mags.sort(descending=True, dim=1) # sort attn scores in descending order

        current_attn_mags = sorted_attn_mag[:,:k] # get top k attn scores
        
        curr_tokens = torch.gather(compare_tokens, 1, sorted_attn_indx) # sort tokens per label
        curr_tokens = curr_tokens[:,:k]
 
        i+=1 
    # returns the most highly activated tokens across all batches of attention labels
    return  curr_tokens, current_attn_mags
    
    

def get_top_cls_drop_across_f_id(lit_model : LitDictionaryLearning, tokens, attn_mask, f_acts, f_id, k=5):
    cls_diff = lit_model.get_ablated_probability_difference(tokens, attn_mask, f_acts=f_acts, f_id=f_id)
    # B x C dimensional
    cls_max_observed_drop = cls_diff.min(dim=0).values
    topk_cls_drops, topk_cls_idx = torch.topk(cls_max_observed_drop, k, largest=False)
    return topk_cls_drops.detach(), topk_cls_idx.detach() # so we can get the most negative drops and their respective classes

# Should return f x k tensor of top k classes for each feature
def get_top_cls_mag_across_feature_ids(lit_model : LitDictionaryLearning, tokens, attn_mask, f_acts, f_ids, k=5):
    top_cls_per_feature = torch.zeros(f_acts.shape[1], k).int().to(tokens.device)
    top_mags_per_feature = torch.zeros(f_acts.shape[1], k).to(tokens.device)
    for f_id in f_ids:
        top_cls_drops, top_cls_idx = get_top_cls_drop_across_f_id(lit_model, tokens, attn_mask, f_acts, f_id.item(), k=k)
        top_cls_per_feature[f_id.item()] = top_cls_idx.int()
        top_mags_per_feature[f_id.item()] = top_cls_drops.detach()
    return top_cls_per_feature, top_mags_per_feature

def compare_top_cls_across_feature_ids(curr_cls, new_cls, curr_mag, new_mag, k):
    compare_cls = torch.cat([curr_cls, new_cls], dim=1)
    compare_mag = torch.cat([curr_mag, new_mag], dim=1)
    compare_mag, compare_idx = compare_mag.sort(descending=False,dim=1)
    curr_mag = compare_mag[:,:k]
    curr_cls = torch.gather(compare_cls, dim=1, index=compare_idx)
    curr_cls = curr_cls[:,:k]
    return curr_cls, curr_mag


def get_sparse_top_tokens_per_feature(dataloader, lit_model, device, threshold, num_batches=None, k=5):
    iterator = iter(dataloader)
    top_tokens_per_feature = torch.zeros(lit_model.dictionary.W_dec.shape[0], k)
    top_mags_per_feature = torch.zeros(lit_model.dictionary.W_dec.shape[0], k)
    i = 0
    if num_batches == None:
        num_batches = len(dataloader)
    while i < num_batches:
        batch = next(iterator)
        tokens, targets, attn_mask = batch.data, batch.targets, batch.attention_mask
        f_acts, f_ids_activated = get_f_acts_activated(tokens.to(device), attn_mask.to(device), lit_model, device, threshold=threshold)
        top_tokens_across_feature_ids, top_mags_across_feature_ids = get_top_tokens_mag_across_feature_ids(f_acts, tokens.to(device), k=k)
        top_tokens_per_feature, top_mags_per_feature = compare_top_tokens_across_feature_ids(top_tokens_per_feature, top_tokens_across_feature_ids, top_mags_per_feature, top_mags_across_feature_ids, k)
        i+=1

    return top_tokens_per_feature, top_mags_per_feature

def get_sparse_tokens_cls_feature(dataloader, lit_model : LitDictionaryLearning, device, threshold, num_batches=None, k=8):
    iterator = iter(dataloader)
    f_size = None
    if type(lit_model.dictionary) is not SparseAutoEncoderGG:
        f_size = lit_model.dictionary.decoder.weight.shape[1] # same now.
    else:
        f_size = lit_model.dictionary.autoencoder.decoder.weight.shape[1] # shape is different since it is a linear layer

    top_cls_per_feature = torch.zeros(f_size, k).to(device)
    top_cls_mags_per_feature = torch.zeros(f_size, k).to(device)

    top_tokens_per_feature = torch.zeros(f_size, k).to(device)
    top_tokens_mags_per_feature = torch.zeros(f_size, k).to(device)

    all_f_ids_activated = torch.tensor([]).int()
    i = 0
    if num_batches == None:
        num_batches = len(dataloader)

    while i < num_batches:
        batch = next(iterator)
        tokens, targets, attn_mask = batch.data, batch.targets, batch.attention_mask
        print("i:", i)
        f_acts, f_ids_activated = get_f_acts_activated(tokens.to(device), attn_mask.to(device), lit_model, device, threshold=threshold)
        top_cls_across_feature_ids, top_cls_mags_across_feature_ids = get_top_cls_mag_across_feature_ids(lit_model=lit_model, 
                                                                                                     tokens=tokens.to(device),
                                                                                                     attn_mask=attn_mask.to(device),
                                                                                                     f_acts=f_acts,
                                                                                                     f_ids=f_ids_activated,
                                                                                                    k=k)
        print(top_cls_across_feature_ids.device)
        print(top_cls_per_feature.device)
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



def load_dictionary(path="/srv/local/data/johnwu3/medical-coding-reproducibility/figs/dictionaries/l1_sparse_dictionary_1000.json"):
    with open(path, 'r') as f:
        return json.load(f)
    
def write_data_json(df, path):
    with open(path, 'w') as f:
        json.dump(df, f, indent=4)

import os

def get_chkpt_path(dataset="mimiciii_clean", type="L1", serv=4):
    # base_dir = "/srv/local/data/jw3/dictionary_learning"
    base_dir = "/home/johnwu3/MIMIC_DictionaryLearning/emnlp_baselines"

    if dataset == "mimiciii_clean":
        if type == "L1":
            # os.path.join(base_dir, "mimiciii_clean", "chkpts", "best-checkpoint-v9.ckpt") old.
            return os.path.join("experiments", "emnlp", dataset, "chkpts", type, "best-chkpt-lr0.001-l12e-05-f6144-mimiciii_clean-L1.ckpt")
        elif type == "SPINE":
            # os.path.join(base_dir, "mimiciii_clean", "chkpts", "best-checkpoint-mimiciii_clean-v1.ckpt") -> old
            chkpt_path = os.path.join("experiments", "emnlp", dataset, "chkpts", type, "best-chkpt-lr0.001-asl1-psl1-f6144-mimiciii_clean-SPINE.ckpt")
            return chkpt_path
        elif type == "L1_GG":
            lr = "0.001"
            l1 = "0.001"
            f = "12288"
            return os.path.join(base_dir, dataset, "chkpts", "L1_GG", f"best-chkpt-lr{lr}-l1{l1}-f{f}-{dataset}-L1_GG.ckpt")
    elif dataset == "mimiciv_icd9":
        if type == "L1":
            return os.path.join(base_dir, "mimiciv_icd9", "chkpts", "L1", "best-chkpt-lr1e-05-l10.001-f12288-mimiciv_icd9-L1.ckpt")
        elif type == "SPINE":
            lr = "1e-06"
            asl = "1.5"
            psl = "1.5"
            f = "12288"
            return os.path.join(base_dir, "mimiciv_icd9", "chkpts", "SPINE", f"best-chkpt-lr{lr}-asl{asl}-psl{psl}-f{f}-{dataset}-SPINE.ckpt")
        elif type == "L1_GG":
            lr = "0.001"
            l1 = "0.001"
            f = "12288"
            return os.path.join(base_dir, "mimiciv_icd9", "chkpts", "L1_GG", f"best-chkpt-lr{lr}-l1{l1}-f{f}-{dataset}-L1_GG.ckpt")
    elif dataset == "mimiciv_icd10":
        if type == "L1":
            return os.path.join(base_dir, "mimiciv_icd10", "chkpts", "L1", "best-chkpt-lr1e-05-l10.001-f12288-mimiciv_icd10-L1.ckpt")
        elif type == "SPINE":
            lr = "0.001"
            f = "12288"
            asl = "1.5"
            psl = "1"
            return os.path.join(base_dir, "mimiciv_icd10", "chkpts", "SPINE", f"best-chkpt-lr{lr}-asl{asl}-psl{psl}-f{f}-{dataset}-SPINE.ckpt")
        elif type == "L1_GG":
            lr = "0.001"
            l1 = "0.001"
            f = "12288"
            return os.path.join(base_dir, "mimiciv_icd10", "chkpts", "L1_GG", f"best-chkpt-lr{lr}-l1{l1}-f{f}-{dataset}-L1_GG.ckpt")
    else:
        raise ValueError("Invalid dataset")
    

# mimiciv_icd10/mimic-dict-learning-lr-1e-05-l1-0.001-f-12288-mimiciv_icd10-T10-L1/mimiciv_icd10-8192-10-l10.001 
    
def initialize_cfg(lr,l1):
    cfg = {
        "seed": 49,
        "batch_size": 8192,
        "buffer_mult": 384,
        "lr": lr,
        "num_tokens": int(2e9),
        "l1_coeff": l1,
        "beta1": 0.9,
        "beta2": 0.99,
        "dict_mult": 16,
        "seq_len": 128,
        "d_mlp": 768,
        "enc_dtype":"fp32",
        "remove_rare_dir": False,
        "gpu": 4,
        "n_classes": 3681,
        "asl_coeff": 1,
        "psl_coeff": 1,
        "reconstruction_loss_coeff": 1,
        "chunk_size": 1}
    return cfg


def ensure_directory_exists(directory_path):
    """
    Checks if the specified directory exists, and creates it if it doesn't.

    Args:
        directory_path (str): The path of the directory to check and create.

    Returns:
        None
    """
    try:
        if not os.path.exists(directory_path):
            os.makedirs(directory_path)
            print(f"Directory '{directory_path}' created successfully.")
        else:
            print(f"Directory '{directory_path}' already exists.")
    except OSError as e:
        print(f"Failed to create directory '{directory_path}'.")
        raise e

def macro_f1_score(y_pred, y_true):
    """
    Calculates the macro-averaged F1 score.
    
    Args:
        y_pred (torch.Tensor): The model's output predictions.
        y_true (torch.Tensor): The true labels.
        threshold (float): The threshold for binarizing the predictions.
    
    Returns:
        float: The macro-averaged F1 score.
    """
    
    f1_scores = []
    for c in range(y_true.shape[1]):
        true_positives = torch.sum(y_pred[:, c] * y_true[:, c])
        predicted_positives = torch.sum(y_pred[:, c])
        actual_positives = torch.sum(y_true[:, c])
        
        precision = true_positives / (predicted_positives + 1e-7)
        recall = true_positives / (actual_positives + 1e-7)
        
        f1 = 2 * (precision * recall) / (precision + recall + 1e-7)
        f1_scores.append(f1)
    
    return torch.mean(torch.stack(f1_scores))


def micro_f1_score(y_pred, y_true, num_classes=3681, threshold=0.5):
    """
    Compute the macro F1 score for multi-label classification.
    
    Args:
        y_pred (torch.Tensor): Predicted probabilities or scores of shape (batch_size, num_classes).
        y_true (torch.Tensor): True labels of shape (batch_size, num_classes).
        num_classes (int): Number of classes.
        threshold (float): Threshold value for converting probabilities to binary predictions.
    
    Returns:
        float: Macro F1 score.
    """
    
    true_positives = torch.sum(y_pred * y_true)
    predicted_positives = torch.sum(y_pred)
    actual_positives = torch.sum(y_true)
    precision = true_positives / (predicted_positives + 1e-7)
    recall = true_positives / (actual_positives + 1e-7)
    f1_scores = 2 * (precision * recall) / (precision + recall + 1e-7)
    # if len(f1_scores) == num_classes:
    #     macro_f1 = torch.mean(f1_scores)
    # else:
    #     # Handle cases where some classes are missing in the batch
    #     macro_f1 = torch.sum(f1_scores) / num_classes
    return f1_scores.item()