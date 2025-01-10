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
from scipy.stats import skew, kurtosis

def get_clamped_classes(model, dictionary, label_transform, topk=400, feature_act_increase=5.0):
    # fid clamped classes should be a dictionary with keys as fids, and value with a nested dict of 
    # "top_cls", "top_cls_idxs" , "top_cls_mags", "btm_cls", "btm_cls_idxs" "btm_cls_mags"
    fid_clamped_classes = {}
    nTokens = 128
    tokens = torch.ones(1, 1, nTokens).int().to(device)
    attn_mask = torch.ones(1,1, nTokens).int().to(device)
    og_hidden_out = model.get_hidden_output(tokens.to(device), attn_mask.to(device))
    og_hidden_out = og_hidden_out.view(1,nTokens,-1)
    with torch.no_grad():
        og_pred = torch.sigmoid(model.get_reconstructed_logits(og_hidden_out))
    cls_mat = []
    f_acts = dictionary.encode(og_hidden_out)
    print("f_acts max:", f_acts.max().item())
    for fid in range(f_acts.shape[-1]):
        # decode with added increase feature activations with reconstructed activations
        if fid > 0:
            f_acts[:,:,fid - 1] -= feature_act_increase
        f_acts[:,:,fid] += feature_act_increase
        clamped_hidden_out = dictionary.decode(f_acts)
        with torch.no_grad():
            clamped_pred = torch.sigmoid(model.get_reconstructed_logits(clamped_hidden_out))
        
        pred_diff = clamped_pred - og_pred
        cls_mat.append(pred_diff.cpu())
        top_mags, top_cls_idxs = torch.sort(pred_diff, descending=True)
        btm_cls_mags, btm_cls_idxs = torch.sort(pred_diff, descending=False)
        top_cls = []
        btm_cls = []
        for i in range(topk):
            top_cls.append(label_transform.index2target[top_cls_idxs[0][i].item()])
            btm_cls.append(label_transform.index2target[btm_cls_idxs[0][i].item()])
        fid_clamped_classes[fid] = {"top_cls": top_cls, "top_cls_idxs": top_cls_idxs[0,:topk].tolist(), "top_cls_mags": top_mags[0,:topk].tolist(), "btm_cls": btm_cls, "btm_cls_idxs": btm_cls_idxs[0,:topk].tolist(), "btm_cls_mags": btm_cls_mags[0,:topk].tolist()}
    cls_mat = torch.cat(cls_mat, dim=0)
    print(cls_mat.shape)
    return fid_clamped_classes, cls_mat


def get_clamped_classes_baseline(model, dictionary, label_transform, device, topk=400, feature_act_increase=5.0):
    # fid clamped classes should be a dictionary with keys as fids, and value with a nested dict of 
    # "top_cls", "top_cls_idxs" , "top_cls_mags", "btm_cls", "btm_cls_idxs" "btm_cls_mags"
    fid_clamped_classes = {}
    nTokens = 128
    tokens = torch.ones(1, 1, nTokens).int().to(device)
    attn_mask = torch.ones(1,1, nTokens).int().to(device)
    og_hidden_out = model.get_hidden_output(tokens.to(device), attn_mask.to(device))
    og_hidden_out = og_hidden_out.view(1,nTokens,-1)
    with torch.no_grad():
        og_pred = torch.sigmoid(model.get_reconstructed_logits(og_hidden_out))

    f_acts = dictionary.encode(og_hidden_out.squeeze())
    print("f_acts max:", f_acts.max().item())
    f_vecs = []
    for fid in range(f_acts.shape[-1]):
        f_vecs.append(dictionary.get_dictionary_value(fid).to(device).to(og_hidden_out.dtype))

    cls_mat = []
    for fid in range(f_acts.shape[-1]):
        # decode with added increase feature activations with reconstructed activations
        # if fid > 0:
        #     f_acts[:,:,fid - 1] -= feature_act_increase
        # f_acts[:,:,fid] += feature_act_increase
        clamped_hidden_out = og_hidden_out + (feature_act_increase * f_vecs[fid]).view(1,1,-1)
        with torch.no_grad():
            clamped_pred = torch.sigmoid(model.get_reconstructed_logits(clamped_hidden_out))
        
        pred_diff = clamped_pred - og_pred
        cls_mat.append(pred_diff.cpu())
        top_mags, top_cls_idxs = torch.sort(pred_diff, descending=True)
        btm_cls_mags, btm_cls_idxs = torch.sort(pred_diff, descending=False)
        top_cls = []
        btm_cls = []
        for i in range(topk):
            top_cls.append(label_transform.index2target[top_cls_idxs[0][i].item()])
            btm_cls.append(label_transform.index2target[btm_cls_idxs[0][i].item()])
        fid_clamped_classes[fid] = {"top_cls": top_cls, "top_cls_idxs": top_cls_idxs[0,:topk].tolist(), "top_cls_mags": top_mags[0,:topk].tolist(), "btm_cls": btm_cls, "btm_cls_idxs": btm_cls_idxs[0,:topk].tolist(), "btm_cls_mags": btm_cls_mags[0,:topk].tolist()}

    cls_mat = torch.cat(cls_mat, dim=0)
    print(cls_mat.shape)
    return fid_clamped_classes, cls_mat

def get_clamped_cls_stats(clamped_cls, threshold = 0.5):
    unique_cls_affected = set()
    total_cls_saved = set()
    relevant_fids = set()
    stats = {}
    for fid, context in clamped_cls.items():
        cls_idxs = context["top_cls_idxs"]
        cls_mags = context["top_cls_mags"]
        for i in range(len(cls_idxs)):
            if cls_mags[i] > threshold:
                relevant_fids.add(fid)
                unique_cls_affected.add(cls_idxs[i])
            total_cls_saved.add(cls_idxs[i])
    print("Total Number of Unique Classes Saved: ", len(unique_cls_affected))
    print("Total Number of Classes Saved: ", len(total_cls_saved))
    print("Total Number of meaningful features:", len(relevant_fids))
    stats["num_unique_cls_affected_flipped"] = len(unique_cls_affected)
    stats["num_cls_saved"] = len(total_cls_saved)
    stats["Meaningful Features"] = len(relevant_fids)
    return stats

def cosine_similarity_matrix(tensor):
    # Normalize the tensor
    norm_tensor = tensor / tensor.norm(dim=1, keepdim=True)
    
    # Compute the matrix multiplication
    similarity_matrix = torch.mm(norm_tensor, norm_tensor.t())
    
    return similarity_matrix

def average_upper_triangle(matrix):
    # Set the diagonal and lower triangle elements to zero
    mask = torch.triu(torch.ones_like(matrix), diagonal=1).bool()
    matrix[~mask] = 0
    
    # Sum the values in the upper triangle
    sum_values = matrix.sum()
    
    # Count the number of elements in the upper triangle
    num_elements = matrix.nonzero().size(0)
    
    # Compute the average
    average = sum_values / num_elements
    
    return average

def get_cls_metrics(cls_mat, threshold = 0.5):
    stats = {}
    skewness_metrics = []
    kurtosis_metrics = []
    absolute_quantity_metrics = []
    absolute_quantity_metrics_per_f = []
    cls = []
    for i in range(cls_mat.shape[0]):
        num_cls_per_f = torch.sum(cls_mat[i] > threshold).item()
        absolute_quantity_metrics_per_f.append(num_cls_per_f)

    for i in range(cls_mat.shape[1]):
        num_features_flipping_cls = torch.sum(cls_mat[:, i] > threshold).item() # greater than 0.5 probably makes sense yeah?
        absolute_quantity_metrics.append(num_features_flipping_cls)
        skewness_metrics.append(skew(cls_mat[:,i].numpy()))
        kurtosis_metrics.append(kurtosis(cls_mat[:,i].numpy()))
        cls.append(cls_mat[:,i].max().item())
    skewness_metrics = np.array(skewness_metrics)
    cls = np.array(cls)
    kurtosis_metrics = np.array(kurtosis_metrics)
    absolute_quantity_metrics = np.array(absolute_quantity_metrics)
    absolute_quantity_metrics_per_f = np.array(absolute_quantity_metrics_per_f)

    stats["mean_cls_per_f"] = np.mean(absolute_quantity_metrics_per_f)
    stats["median_cls_per_f"] = np.median(absolute_quantity_metrics_per_f)
    stats["std_cls_per_f"] = np.std(absolute_quantity_metrics_per_f)
    stats["mean_meaningful_f_per_cls"] = np.mean(absolute_quantity_metrics)
    stats["median_meaningful_f_per_cls"] = np.median(absolute_quantity_metrics)
    stats["std_meaingful_f_per_cls"] = np.std(absolute_quantity_metrics)

    stats["Moment Kurtosis Mean"] = np.mean(kurtosis_metrics)
    stats["Moment Kurtosis Median"] = np.median(kurtosis_metrics)
    stats["Moment Kurtosis Std"] = np.std(kurtosis_metrics)
    stats["Moment Skewness Mean"] = np.mean(skewness_metrics)
    stats["Moment Skewness Median"] = np.median(skewness_metrics)
    stats["Moment Skewness Std"] = np.std(skewness_metrics)
    stats["Mean Max Class Increase"] = np.mean(cls)
    stats["Median Max Class Increase"] = np.median(cls)
    stats["Std Max Class Increase"] = np.std(cls)

    stats["Mean_Cos_Similarity"] = average_upper_triangle(cosine_similarity_matrix(cls_mat)).item()

    print(stats)
    return stats


def get_experiment_stats(baseline, dataset, model, dictionary, label_transform, device, topk=300):
    incs = [1.0, 5.0, 10.0, 50.0, 100.0, 200.0]
    skewedness_stds = []
    skewedness_means = []
    kurtosis_means = []
    kurtosis_stds = []
    num_cls_affected = []
    num_meaningful_features = []
    num_total_cls_saved = []
    mean_f_per_cls = []
    std_f_per_cls = []
    mean_cls_per_f = []
    std_cls_per_f = []
    cosine_sim_cls_mats = []
    for inc in incs:
        if baseline != "L1" and baseline != "SPINE":
            clamped_cls, cls_mat = get_clamped_classes_baseline(model, dictionary, label_transform, device, feature_act_increase=inc, topk=topk)
        else:
            clamped_cls, cls_mat = get_clamped_classes(model, dictionary, label_transform, feature_act_increase=inc, topk=topk)
        stats = get_clamped_cls_stats(clamped_cls)
        metrics = get_cls_metrics(cls_mat)
        num_cls_affected.append(stats["num_unique_cls_affected_flipped"])
        skewedness_means.append(metrics["Moment Skewness Mean"])
        skewedness_stds.append(metrics["Moment Skewness Std"])
        kurtosis_stds.append(metrics["Moment Kurtosis Std"])
        kurtosis_means.append(metrics["Moment Kurtosis Mean"])
        num_meaningful_features.append(stats["Meaningful Features"])
        num_total_cls_saved.append(stats["num_cls_saved"])
        mean_f_per_cls.append(metrics["mean_meaningful_f_per_cls"])
        std_f_per_cls.append(metrics["std_meaingful_f_per_cls"])
        mean_cls_per_f.append(metrics["mean_cls_per_f"])
        std_cls_per_f.append(metrics["std_cls_per_f"])
        cosine_sim_cls_mats.append(metrics["Mean_Cos_Similarity"])

    my_dict = {}
    for key in stats:
        my_dict[key] = stats[key]
    for key in metrics:
        my_dict[key] = metrics[key]
    
    my_dict["num_cls_affected"] = num_cls_affected
    my_dict["skewedness_means"] = skewedness_means
    my_dict["kurtosis_means"] = kurtosis_means  
    my_dict["feature_act_increases"] = incs
    my_dict["skewedness_stds"] = skewedness_stds
    my_dict["kurtosis_stds"] = kurtosis_stds
    my_dict["num_meaningful_features"] = num_meaningful_features
    my_dict["num_total_cls_saved"] = num_total_cls_saved
    my_dict["mean_f_per_cls"] = mean_f_per_cls 
    my_dict["std_f_per_cls"] = std_f_per_cls
    my_dict["mean_cls_per_f"] = mean_cls_per_f
    my_dict["std_cls_per_f"] = std_cls_per_f
    my_dict["cosine_sim_cls_mats"] = cosine_sim_cls_mats

    with open(f"figs/emnlp_revision/{dataset}/{baseline}_clamping_data.json", "w") as f:
        json.dump(my_dict, f, indent=4)
    return my_dict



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
batch_size = 16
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
        get_experiment_stats(baseline, dataset, plm_icd, pca, label_transform, device, topk=500)
        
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
        get_experiment_stats(baseline, dataset, plm_icd, ica, label_transform, device, topk=500)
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
        get_experiment_stats(baseline, dataset, plm_icd, relu, label_transform, device, topk=500)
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
        get_experiment_stats(baseline, dataset, plm_icd, random_dict, label_transform, device, topk=500)
    else:
      print("Saving Random Dictionary!")
      random_dict = RandomDict(activation_size=cfg['d_mlp'])
      torch.save(random_dict, os.path.join(output_folder, "random.pt"))


# NOT A BASELINE
else:
    print(f"Loading {baseline} Dictionary!")
    test_loader, text_encoder, label_transform, text_transform = get_interpret_objs(dataset, batch_size)
    chkpt_path = get_chkpt_path(dataset, baseline)
    if baseline == "L1_GG":
        # cfg = initialize_cfg(lr=1e-05, l1=0.001)
        cfg["dict_mult"] = 16
        lit_model = LitDictionaryLearningMemoryEfficient.load_from_checkpoint(chkpt_path, 
                                                       cfg=cfg, 
                                                       plm_path="RoBERTa-base-PM-M3-Voc-hf", 
                                                       n_classes=num_classes, 
                                                       dataset=dataset,
                                                       type=baseline,
                                                       map_location=device)
    else:
        if dataset != "mimiciii_clean":
            cfg["dict_mult"] = 16
        lit_model = LitDictionaryLearningMemoryEfficient.load_from_checkpoint(chkpt_path, 
                                                       cfg=cfg, 
                                                       plm_path="RoBERTa-base-PM-M3-Voc-hf", 
                                                       n_classes=num_classes, 
                                                       dataset=dataset,
                                                       type=baseline,
                                                       map_location=device)
    
    print("Let's try again:", chkpt_path)

    plm_icd = lit_model.lm 
    dictionary = lit_model.dictionary
    # since baseline is dense, no need for context_len
    get_experiment_stats(baseline, dataset, plm_icd, dictionary, label_transform, device, topk=500)