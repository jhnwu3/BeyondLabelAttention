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



### MAIN STARTS HERE ###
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
      "gpu": get_gpu(),
      "n_classes": 3681,
      "asl_coeff": 1,
      "psl_coeff": 1,
      "reconstruction_loss_coeff": 1,
      "chunk_size": 128
      }


topk = 20
sparsity = 50
nRuns = 1
dataset = get_dataset()
num_classes = get_classes(dataset)
baseline = get_baseline()
gpu = get_gpu()
batch_size = 2
context_len = 3
# num_batches_ablation = None
num_batches_dictionary = None # just use a largish enough number, bc we need to construct the dictionary with the entire test set?

# output_folder = f"/srv/local/data/jw3/dictionary_learning/{dataset}/baselines" # for models
output_folder = f"/home/johnwu3/MIMIC_DictionaryLearning/emnlp_baselines/{dataset}/baselines"
baseline_path = os.path.join(output_folder, f"{baseline}.pt") # for baselines
print("Baseline Path:", baseline_path)
device = torch.device(f"cuda:{gpu}" if torch.cuda.is_available() else "cpu")
# torch.cuda.set_device(cfg["gpu"])
torch.set_float32_matmul_precision('medium')
print("Device:", device)

# get the LM
print_gpu_memory_usage("Before Model Load")
chkpt_path = get_chkpt_path(dataset, "L1")
print("Loading:", chkpt_path)
lit_model = None
# check if we are baselining a sparse autoencoder or not, o.w use some random SAENC model to run the experiment
if baseline != "TOPK":
    if dataset != "mimiciii_clean" and baseline != "L1_GG" and baseline != "L1" and baseline != "SPINE":
        cfg = initialize_cfg(lr=1e-05, l1=0.001)
        cfg["dict_mult"] = 16
        lit_model = LitDictionaryLearning.load_from_checkpoint(chkpt_path, 
                                                            cfg=cfg, 
                                                            plm_path="RoBERTa-base-PM-M3-Voc-hf", 
                                                            n_classes=num_classes, 
                                                            dataset=dataset,
                                                            type="L1",
                                                            map_location=device)
    else:
        print(cfg["dict_mult"])
        lit_model = LitDictionaryLearning.load_from_checkpoint(chkpt_path, 
                                                            cfg=cfg, 
                                                            plm_path="RoBERTa-base-PM-M3-Voc-hf", 
                                                            n_classes=num_classes, 
                                                            dataset=dataset,
                                                            type="L1",
                                                            map_location=device)

sentence_transformer = SentenceTransformer('sentence-transformers/all-mpnet-base-v2')
print_gpu_memory_usage("After Model Load")

output_data_folder = f"figs/emnlp_revision/{dataset}/{baseline}/"
if baseline == "PCA":
    if os.path.exists(baseline_path):
        # just testing for now
        test_loader, text_encoder, label_transform, text_transform = get_interpret_objs(dataset, batch_size)
        print("PCA Dictionary Already Exists!")
        pca = torch.load(baseline_path, map_location=device)
        pca.to_device(device)
        print("PCA Dictionary Loaded!")

        plm_icd = lit_model.lm 
        # since baseline is dense, no need for context_len
        contexts = get_all_dictionary_contexts_baseline(test_loader, plm_icd, pca, text_transform, num_batches_dictionary, device, topk=20, context_len=context_len, buffer_size=100, sparse=False)
        save_baseline_contexts(dataset, contexts, batch_size, num_batches_dictionary, baseline)
    else:
        if dataset == "mimiciii_clean":
            train_tokens, train_hidden_activations, val_loader, test_loader = get_dask_datasets(dataset)
            combined_chunk_size = 50
            last_nonzero_token = train_tokens.blocks.shape[0] - 1
            pca = BatchedPCA(n_dims = cfg['d_mlp'],device=device)
            print("Training PCA Dictionary Now!")
            for i in range(0, train_tokens.blocks.shape[0], combined_chunk_size):
                # make sure if we have too many combined chunks, we don't go out of bounds
                train_data = None
                if i + combined_chunk_size > last_nonzero_token:
                    train_data = HiddenActivation(train_tokens.blocks[i:last_nonzero_token].compute(), train_hidden_activations.blocks[i:last_nonzero_token].compute())
                else: 
                    train_data = HiddenActivation(train_tokens.blocks[i:i+combined_chunk_size].compute(), train_hidden_activations.blocks[i:i+combined_chunk_size].compute())
            
                dataloader = DataLoader(train_data, batch_size=cfg["batch_size"], shuffle=True)  
                for batch in dataloader:
                    token_id, hidden_activation = batch
                    pca.train_batch(hidden_activation.to(device))

            pca_ld = pca.to_learned_dict(sparsity=cfg['d_mlp'])
            torch.save(pca_ld, baseline_path)
            print("Done Training for PCA!")
            pca_top_k = pca.to_topk_dict(sparsity)
            torch.save(pca_top_k, os.path.join(output_folder, "pca_topk.pt"))
        else:
            train_loader, val_loader, test_loader = get_original_datasets(dataset)
            pca = BatchedPCA(n_dims = cfg['d_mlp'], device=device)
            print("Training PCA Dictionary Now!")
            for batch in train_loader:
                data, targets, attn_mask = batch.data, batch.targets, batch.attention_mask
                # print("HERE")
                b,c,nc = data.shape
                with torch.no_grad():
                    plm_activations = lit_model.lm.get_hidden_output(data.to(device), attention_mask=attn_mask.to(device)).detach()

                # eliminate all the pads
                tokens_not_pad = data.flatten() != 1
                tokens_not_pad = torch.nonzero(tokens_not_pad).view(-1)
                plm_activations = plm_activations.view(b*c*nc, -1)[tokens_not_pad]
                L, d = plm_activations.shape
                n = 1024  # Adjust as needed

                # Randomly sample for diverse token representation learning!
                indices = torch.randperm(L)[:n]
                plm_activations = plm_activations[indices]
                pca.train_batch(plm_activations.to(device))
            
            pca_ld = pca.to_learned_dict(sparsity=cfg['d_mlp'])
            torch.save(pca_ld, baseline_path)
            print("Done Training for PCA!")
            pca_top_k = pca.to_topk_dict(sparsity)
            torch.save(pca_top_k, os.path.join(output_folder, "pca_topk.pt"))

elif baseline == "ICA":
    if os.path.exists(baseline_path):
        # chkpt_path = "/srv/local/data/johnwu3/dictionary_learning/mimiciii_clean/chkpts/best-checkpoint-v9.ckpt"
        print("ICA Dictionary Already Exists!")
        ica = torch.load(baseline_path)
        ica.to_device(device)
        print("ICA Dictionary Loaded!")

        # ablation experiments
        test_loader, text_encoder, label_transform, text_transform = get_interpret_objs(dataset, batch_size)
        plm_icd = lit_model.lm 
        # since baseline is dense, no need for context_len
        contexts = get_all_dictionary_contexts_baseline(test_loader, plm_icd, ica, text_transform, num_batches_dictionary, device, topk=20, context_len=context_len, buffer_size=100, sparse=False)
        save_baseline_contexts(dataset, contexts, batch_size, num_batches_dictionary, baseline)
    else:
        print("Training ICA Dictionary Now!")
        if dataset =="mimiciii_clean":
            ica = ICAEncoder(activation_size=cfg['d_mlp'])
            # according to the authors, they couldn't fit everything in memory, so we also follow the same approach
            train_tokens, train_hidden_activations, val_loader, test_loader = get_dask_datasets(dataset)
            combined_chunk_size = 10
            last_nonzero_token = train_tokens.blocks.shape[0] - 1
            print("Training ICA Dictionary Now!")
            # apparently ICA is super slow, so we simply just run it on a chunk!
            plm_activation_chunk = train_hidden_activations.blocks[0:0+combined_chunk_size].compute()
            plm_activation_chunk = torch.from_numpy(plm_activation_chunk).to(device)
            ica.train(plm_activation_chunk)
            print("Done Training for ICA!")
            torch.save(ica, baseline_path)
            ica_top_k = ica.to_topk_dict(sparsity)
            torch.save(ica_top_k, os.path.join(output_folder, f"{baseline}_topk.pt"))
        else: 
            ica = ICAEncoder(activation_size=cfg['d_mlp'])
            train_loader, val_loader, test_loader = get_original_datasets(dataset)
            print("Training ICA Dictionary Now!")
            # accumulate n chunks of data to train the dictionary since ICA is unstable
            i = 0 
            n_batches = 2000 # 2000 * 1024 ~ 2,000,000 activations (before ICA crashes)
            iterator = iter(train_loader)
            ica_activations = []
            while i < n_batches:
                batch = next(iterator)
                data, targets, attn_mask = batch.data, batch.targets, batch.attention_mask
                # print("HERE")
                b,c,nc = data.shape
                with torch.no_grad():
                    plm_activations = lit_model.lm.get_hidden_output(data.to(device), attention_mask=attn_mask.to(device)).detach()

                # eliminate all the pads
                tokens_not_pad = data.flatten() != 1
                tokens_not_pad = torch.nonzero(tokens_not_pad).view(-1)
                plm_activations = plm_activations.view(b*c*nc, -1)[tokens_not_pad]
                L, d = plm_activations.shape
                n = 1024
                indices = torch.randperm(L)[:n]
                plm_activations = plm_activations[indices].cpu().squeeze()
                ica_activations.append(plm_activations)
                i+=1

            ica_activations = torch.cat(ica_activations, dim=0)
            ica.train(ica_activations.to(device))
            print("Done Training for ICA!")
            torch.save(ica, baseline_path)
            ica_top_k = ica.to_topk_dict(sparsity)
            torch.save(ica_top_k, os.path.join(output_folder, f"{baseline}_topk.pt"))

elif baseline == "RELU":
    if os.path.exists(os.path.join(output_folder, "relu.pt")):
        test_loader, text_encoder, label_transform, text_transform = get_interpret_objs(dataset, batch_size)
        print("RELU Dictionary Already Exists!")
        relu = torch.load(os.path.join(output_folder, "relu.pt"))
        relu.to_device(device)
        print("RELU Dictionary Loaded!")

        num_batches = None # change here None- runs whole test set
        plm_icd = lit_model.lm 
        # since baseline is dense, no need for context_len
        contexts = get_all_dictionary_contexts_baseline(test_loader, plm_icd, relu, text_transform, num_batches_dictionary, device, topk=20, context_len=context_len, buffer_size=100, sparse=False)
        save_baseline_contexts(dataset, contexts, batch_size, num_batches_dictionary, baseline)
    else: 
        print("Training RELU Dictionary Now!")
        relu = IdentityReLU(activation_size=cfg['d_mlp'])
        torch.save(relu, os.path.join(output_folder, "relu.pt"))
        print("Saved RELU Dictionary!")
    
elif baseline == "RANDOM":
    if os.path.exists(os.path.join(output_folder, "random.pt")):
        test_loader, text_encoder, label_transform, text_transform = get_interpret_objs(dataset, batch_size)
        print("Random Dictionary Already Exists!")
        random_dict = torch.load(os.path.join(output_folder, "random.pt"))
        random_dict.to_device(device)
        print("Random Dictionary Loaded!")
        num_batches = None # change here None- runs whole test set
        # full ablation vs. full ablation with f_ids of just top class
        plm_icd = lit_model.lm 
        # since baseline is dense, no need for context_len
        contexts = get_all_dictionary_contexts_baseline(test_loader, plm_icd, random_dict, text_transform, num_batches_dictionary, device, topk=20, context_len=context_len, buffer_size=100, sparse=False)
        save_baseline_contexts(dataset, contexts, batch_size, num_batches_dictionary, baseline)
    else:
      print("Saving Random Dictionary!")
      random_dict = RandomDict(activation_size=cfg['d_mlp'])
      torch.save(random_dict, os.path.join(output_folder, "random.pt"))


# NOT A BASELINE
else:
    print(f"Loading {baseline} Dictionary!")
    # note test_loader is actually the entire dataset now?
    test_loader, text_encoder, label_transform, text_transform = get_interpret_objs(dataset, batch_size)
    chkpt_path = get_chkpt_path(dataset, baseline)

    plm_icd = None 
    dictionary = None
    if baseline == "L1_GG" or baseline == "SPINE":
        # cfg = initialize_cfg(lr=1e-05, l1=0.001)
        if baseline == "L1_GG":
            cfg["dict_mult"] = 16
        lit_model = LitDictionaryLearningMemoryEfficient.load_from_checkpoint(chkpt_path, 
                                                       cfg=cfg, 
                                                       plm_path="RoBERTa-base-PM-M3-Voc-hf", 
                                                       n_classes=num_classes, 
                                                       dataset=dataset,
                                                       type=baseline,
                                                       map_location=device)
        plm_icd = lit_model.lm
        dictionary = lit_model.dictionary

    elif baseline == "L1":
        if dataset != "mimiciii_clean":
            cfg["dict_mult"] = 16
        lit_model = LitDictionaryLearning.load_from_checkpoint(chkpt_path, 
                                                       cfg=cfg, 
                                                       plm_path="RoBERTa-base-PM-M3-Voc-hf", 
                                                       n_classes=num_classes, 
                                                       dataset=dataset,
                                                       type=baseline,
                                                       map_location=device)
    
        plm_icd = lit_model.lm 
        dictionary = lit_model.dictionary
    # crappy adaptation of code
    if baseline == "TOPK":
        plm_path="RoBERTa-base-PM-M3-Voc-hf"
        plm_icd = load_plm_icd(plm_path, dataset,  num_classes, device, True)
        dictionary, dictionary_hyperparameters = load_dictionary(dataset, baseline, 8, True, 10)
        dictionary.to(device)

    # since baseline is dense, no need for context_len
    contexts = get_all_dictionary_contexts_baseline(test_loader, plm_icd, dictionary, text_transform, num_batches_dictionary, device, topk=20, context_len=context_len, buffer_size=100, sparse=True)
    save_baseline_contexts(dataset, contexts, batch_size, num_batches_dictionary, baseline)