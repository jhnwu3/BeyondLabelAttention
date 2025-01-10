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
import pickle
from autoencoders.ica import ICAEncoder
from autoencoders.learned_dict import IdentityReLU, RandomDict
from autoencoders.pca import BatchedPCA, PCAEncoder
from scripts.cli import *
from torch.utils.data import DataLoader
from scripts.past_experiments.train_saenc_fast import LitDictionaryLearning
from src.data.transform import Transform
from torch.nn.functional import cosine_similarity
from sentence_transformers import SentenceTransformer, util
from interpret.utils import convert_to_str, inverse_transform_from_indices, get_topk_tokens_attn_across_batches, ensure_directory_exists
from interpret.utils_baseline import get_sparse_tokens_cls_feature_baseline

def build_sparse_dictionary_baseline(dataloader, lit_model, baseline, device, text_transform, label_transform, num_batches, k=5, threshold=0.0001, file_path="sparse_dictionary.json"):
    sparse_dictionary = {}
    top_cls_per_feature, top_cls_mags_per_feature, top_tokens_per_feature, top_tokens_mags_per_feature, all_fids = get_sparse_tokens_cls_feature_baseline(dataloader, 
                                                                                                                                                            lit_model, 
                                                                                                                                                            baseline,
                                                                                                                                                            device, 
                                                                                                                                                            threshold,
                                                                                                                                                            num_batches=num_batches,
                                                                                                                                                              k=k)
    for f_id in all_fids:
        print("fid:", f_id)
        tokens_from_feature = top_tokens_per_feature[f_id, :]
        str_tokens = convert_to_str(tokens_from_feature.unsqueeze(0).to(torch.int), text_transform)[0]
        print(str_tokens)
        top_cls = top_cls_per_feature[f_id]
        top_cls = inverse_transform_from_indices(top_cls, label_transform)
        sparse_dictionary[f_id.item()] = {"tokens": str_tokens, "top_classes": top_cls ,"top_cls_mags": top_cls_mags_per_feature[f_id].tolist()}
        
    with open(file_path, 'w') as f:
        json.dump(sparse_dictionary, f)
    return sparse_dictionary


def build_laat_dictionary(dataloader, lit_model : LitDictionaryLearning, device, num_batches, text_transform, k=5, n_classes=3681, file_path="laat_dictionary.json"):
    dictionary = {}
    selected_tokens, topk_attn_mag = get_topk_tokens_attn_across_batches(dataloader, lit_model, device, num_batches=num_batches, k=k, n_classes=n_classes)

    for label in range(selected_tokens.shape[0]):
        tokens = selected_tokens[label]
        str_tokens = convert_to_str(tokens.unsqueeze(0).to(torch.int), text_transform)[0]
        dictionary[label] = str_tokens
        with open(file_path, 'w') as f:
            json.dump(dictionary, f)

    return dictionary

import einops
def get_feature_activations_baseline(batch, model, dictionary, device):
    tokens, targets, attn_mask = batch.data, batch.targets, batch.attention_mask
    b,c,t = tokens.shape
    h = model.get_hidden_output(tokens.to(device), attn_mask.to(device))
    h = einops.rearrange(h, "b c t d -> (b c t) d")
    feature_acts = dictionary.encode(h)
    tokens = einops.rearrange(tokens, "b c t -> (b c t)")
    return tokens.detach(), feature_acts.detach()

def merge_contexts(current_contexts, next_contexts):
    for f_id, next_context in next_contexts.items():
        if f_id in current_contexts:
            current_context = current_contexts[f_id]
            current_context["context_tokens"] += next_context["context_tokens"]
            current_context["context_string"] += next_context["context_string"]
            current_context["context_f_acts"] += next_context["context_f_acts"]
            current_context["max_score"] += next_context["max_score"]
        else:
            current_contexts[f_id] = next_context
    return current_contexts

def cluster_nonzero_chunks_parallel(tensor):
    # Find the indices of nonzero elements
    nonzero_indices = torch.nonzero(tensor.squeeze())
   
    # # Find the indices where the difference between consecutive nonzero indices is greater than 1
    chunk_boundaries = torch.where(nonzero_indices[1:] - nonzero_indices[:-1] > 1)[0] + 1

    # Split the nonzero indices into chunks
    chunks = torch.tensor_split(nonzero_indices.cpu(), chunk_boundaries.cpu())
    
    return list(chunks)

def is_overlapping(chunk1, chunk2):
    start1, end1 = chunk1
    start2, end2 = chunk2
    return start1 <= end2 and start2 <= end1

def cluster_dense_chunks(test_facts, topk, context_len):
    top_indices = test_facts.sort(descending=True).indices[:topk*30]
    chunks = []
    for i in top_indices:
        start = max(0, i - context_len)
        end = min(len(test_facts), i + context_len + 1)
        chunks.append(torch.arange(start, end))
    
    nChunks = 0
    # some ugly code that essentially just returns all nonoverlapping top chunks in order.
    filtered_chunks = []
    while nChunks < topk and len(chunks) > 0:
        selected_chunk = chunks.pop(0)
        if nChunks == 0:
            filtered_chunks.append(selected_chunk)
            nChunks += 1
        else:
            not_overlap = True
            for chunk in filtered_chunks:
                curr_begin = selected_chunk[0].item()
                curr_end = selected_chunk[-1].item()
                begin = chunk[0]
                end = chunk[-1]
                if is_overlapping((begin, end), (curr_begin, curr_end)):
                    not_overlap = False
                    
            if not_overlap:
                filtered_chunks.append(selected_chunk)
                nChunks += 1

    return filtered_chunks


def get_top_contexts(f_id, feature_acts, tokens, text_transform, topk=10, context_len=4, sparse=True):    
    test_facts = feature_acts[:,f_id].squeeze()
  
    # chunk out consecutive nonzero activations for tokens
    if sparse:
        chunks = cluster_nonzero_chunks_parallel(test_facts.squeeze())
    else:
        chunks = cluster_dense_chunks(test_facts, topk, context_len)
    
    # get max activation for each chunk
    max_f_acts_per_chunk = []
    for chunk in chunks:
        max_f_acts_per_chunk.append(test_facts[chunk].max().item())

    # sort chunks by max activation
    chunk_max_scores, chunk_idxs = torch.tensor(max_f_acts_per_chunk).sort(descending=True)
    # for each chunk, get their context (tokens), and feature activations
    top_chunks_idxs = chunk_idxs[:topk]
    top_contexts = []
    top_context_strings = []
    top_context_f_acts = []
    top_max_scores = []
    for idx, chunk_idx in enumerate(top_chunks_idxs):
        chunk = chunks[chunk_idx]
        start_pos = chunk[0]
        end_pos = chunk[-1]

        context = tokens[start_pos-context_len:end_pos+context_len+1]
        context_string = convert_to_str(context.view(1,-1), text_transform)[0]
        context_f_acts = test_facts[start_pos - context_len:end_pos + context_len + 1]

        top_contexts.append(context)
        top_context_strings.append(context_string)
        top_context_f_acts.append(context_f_acts)
        top_max_scores.append(chunk_max_scores[idx])
        # break

    return {"context_tokens": top_contexts, "context_string": top_context_strings, "context_f_acts": top_context_f_acts, "max_score": top_max_scores}


def compare_top_contexts(current_contexts, next_contexts, topk=10, context_len=4):
    current_contexts = merge_contexts(current_contexts, next_contexts)
    for f_id, curr_context in current_contexts.items():
        # sort by max_score of chunks
        chunk_max_scores, chunk_idxs = torch.tensor(curr_context["max_score"]).sort(descending=True)
   
        top_chunks_idxs = chunk_idxs[:topk]
        top_contexts = {}
        for key in curr_context.keys():
            top_contexts[key] = []
        for idx, chunk_idx in enumerate(top_chunks_idxs):
            for key in curr_context.keys():
                context_item = curr_context[key][chunk_idx.item()]
                top_contexts[key].append(context_item)

        current_contexts[f_id] = top_contexts  

    return current_contexts

def get_batch_dictionary_contexts(tokens, feature_acts, text_transform, topk=10, context_len=4, sparse=True):
    dictionary = {}
    nzero = torch.nonzero(feature_acts.max(dim=0).values)
    for f in nzero:
        f_id = f.item()
        dictionary[f_id] = get_top_contexts(f_id, feature_acts, tokens, text_transform, topk=topk, context_len=context_len, sparse=sparse)
    return dictionary

def get_all_dictionary_contexts_baseline(dataloader, model, dictionary, text_transform, n_batches, device, topk=10, context_len=4, buffer_size=100, sparse=True):
    if n_batches == None:
        n_batches = len(dataloader)
    iterator = iter(dataloader)
    print(n_batches)
    i = 0
    curr_contexts = {}
    buffer_tokens = []
    buffer_feature_acts = []
    while i < n_batches:  
        print("DEBUG:", i)
        batch = next(iterator) 
        with torch.no_grad():
            tokens, feature_acts = get_feature_activations_baseline(batch, model, dictionary, device)
        buffer_tokens.append(tokens.detach().cpu())
        buffer_feature_acts.append(feature_acts.detach().cpu())
        ### There is a bug here, the buffer is not being emptied properly!!! :()
        if n_batches > buffer_size:
            if i % buffer_size == 0:
                buffer_tokens = torch.cat(buffer_tokens, dim=0)
                buffer_feature_acts = torch.cat(buffer_feature_acts, dim=0)
                next_contexts = get_batch_dictionary_contexts(buffer_tokens, buffer_feature_acts, text_transform, topk=topk, context_len=context_len, sparse=sparse)
                if curr_contexts:
                    curr_contexts = compare_top_contexts(curr_contexts, next_contexts, topk=topk, context_len=context_len)
                else:
                    curr_contexts = next_contexts
                buffer_feature_acts = []
                buffer_tokens = []
        # print_gpu_memory_usage(i)
        i+=1 

    # basically, if the buffer is not full, we can just straight up create the contexts
    if n_batches <= buffer_size:
        buffer_tokens = torch.cat(buffer_tokens, dim=0)
        buffer_feature_acts = torch.cat(buffer_feature_acts, dim=0)
        curr_contexts = get_batch_dictionary_contexts(buffer_tokens, buffer_feature_acts, text_transform, topk=topk, context_len=context_len, sparse=sparse)
    elif len(buffer_tokens) > 0: # do one last compare if stuff is leftover
        buffer_tokens = torch.cat(buffer_tokens, dim=0)
        buffer_feature_acts = torch.cat(buffer_feature_acts, dim=0)
        next_contexts = get_batch_dictionary_contexts(buffer_tokens, buffer_feature_acts, text_transform, topk=topk, context_len=context_len, sparse=sparse)
        curr_contexts = compare_top_contexts(curr_contexts, next_contexts, topk=topk, context_len=context_len) # this is leading ot issues?
        buffer_feature_acts = []
        buffer_tokens = []
    return curr_contexts

def reduce_baseline(contexts_dictionary):
    for fid, context_dict in contexts_dictionary.items():
        for i in range(len(context_dict["context_string"])):
            context = context_dict["context_string"][i]
            f_acts = context_dict["context_f_acts"][i]
            tokens = context_dict["context_tokens"][i]
            print(f_acts > 0 )
            # get nonzero indices
            values, indices = torch.sort(f_acts, descending=True)
            topk_indices = indices[:5] # top 5
            # sort those in ascending order to maintain order
            topk_indices = topk_indices.sort()[0]
            new_context_strings = []
            new_context_tokens = []
            new_f_acts = []
            for idx in topk_indices:
                new_context_strings.append(context[idx])
                new_context_tokens.append(tokens[idx])
                new_f_acts.append(f_acts[idx])
            context_dict["context_string"][i] = new_context_strings
            context_dict["context_tokens"][i] = new_context_tokens
            context_dict["context_f_acts"][i] = new_f_acts
            print(context_dict["context_string"][i])
    return contexts_dictionary  

def convert_dict(data_dict):
    for key, value in data_dict.items():
        if isinstance(value, dict):
            data_dict[key] = convert_dict(value)
        elif isinstance(value, list):
            new_list = []
            for item in value:
                if isinstance(item, torch.Tensor):
                    if item.dtype == torch.float32:
                        new_list.append(item.tolist())
                    else:
                        new_list.append(item.to(torch.int).tolist())
                else:
                    new_list.append(item)
            data_dict[key] = new_list
        elif isinstance(value, torch.Tensor):
            if value.dtype == torch.float32:
                data_dict[key] = value.tolist()
            else:
                data_dict[key] = value.to(torch.int).tolist()
    return data_dict

def save_baseline_contexts(dataset, baseline_contexts, batch_size, n_batches, baseline):
    baseline_contexts = convert_dict(baseline_contexts)
    dir = os.path.join("figs", "emnlp_revision", dataset, "dictionary_contexts")
    dir_path = os.path.join(dir, f"fast_bctxt_bs_{batch_size}_nb_{n_batches}_{baseline}.pkl")
    ensure_directory_exists(dir)
    with open(dir_path, "wb") as file:
        pickle.dump(baseline_contexts, file)