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
from circuitsvis.tokens import colored_tokens
import random
import asyncio
import nest_asyncio
import imgkit
import os
from pyppeteer import launch

def get_random_context(fid, random_contexts):
    other_fids = list(random_contexts.keys())
    random_int = random.randint(0, len(other_fids)-1)
    while other_fids[random_int] == fid:
        random_int = random.randint(0, len(other_fids)-1)
    other_fid = other_fids[random_int]
    return random_contexts[other_fid]["context_string"][random.randint(0, len(random_contexts[other_fid]["context_string"])-1)], random_contexts[other_fid]["context_f_acts"][random.randint(0, len(random_contexts[other_fid]["context_f_acts"])-1)]


# Apply the nest_asyncio patch
nest_asyncio.apply()

async def render_html_to_static(html_string):
    print("Launching browser...")
    browser = await launch(headless=True, args=['--no-sandbox'])
    page = await browser.newPage()
    print("Setting page content...")
    await page.setContent(html_string)
    print("Injecting script...")
    await page.evaluate('''() => {
        const script = document.createElement('script');
        script.type = 'module';
        script.src = 'https://unpkg.com/circuitsvis@1.43.2/dist/cdn/esm.js';
        document.body.appendChild(script);
    }''')
    print("Waiting for render function to be available...")
    try:
        await page.waitForFunction('''() => {
            return typeof render !== 'undefined';
        }''', {'timeout': 20000})  # Increased timeout to 20 seconds
    except Exception as e:
        print(f"Error waiting for render function: {e}")
    print("Waiting for visualizations to render...")
    try:
        await page.waitForSelector('div[id^="circuits-vis-"]', {'timeout': 20000})  # Increased timeout to 20 seconds
    except Exception as e:
        print(f"Error waiting for visualizations: {e}")
    await asyncio.sleep(5)  # Additional wait time for content to render completely
    print("Getting page content...")
    static_html = await page.content()
    print("Closing browser...")
    await browser.close()
    return static_html

async def render_html_to_image(html_string, output_path):
    try:
        static_html = await render_html_to_static(html_string)
        print("Converting static HTML to image...")
        options = {
            'enable-local-file-access': '',
            'quality': '100',
            'disable-smart-width': '',
            'zoom': '1.5',
            'format': 'png',
            'xvfb': ''
        }
        imgkit.from_string(static_html, str(output_path), options=options)
        print(f"Image created successfully at {output_path}.")
    except Exception as e:
        print(f"An error occurred: {e}")

def render_contexts(contexts):
    context_string = contexts['context_string']
    context_f_acts = contexts['context_f_acts']

    # return a list of all the context strings and their corresponding feature activations visualized
    visualizations = []
    html_renders = []

    for i in range(len(context_string)):
        visualization = colored_tokens(context_string[i], context_f_acts[i], positive_color="red", min_value=0)
        visualizations.append(visualization)
        html_renders.append(str(visualization))

    stacked_html = '<div style="display: flex; flex-direction: column;">'
    for render in html_renders:
        stacked_html += '<div>' + render + '</div>'

    stacked_html += '</div>'

    return stacked_html, visualizations

def render_contexts_ica(contexts):
    context_string = contexts['context_string']
    context_f_acts = contexts['context_f_acts']

    # return a list of all the context strings and their corresponding feature activations visualized
    visualizations = []
    html_renders = []

    for i in range(len(context_string)):
        modded_context_f_acts = np.array(context_f_acts[i]) + 0.000000000000001
        visualization = colored_tokens(context_string[i], modded_context_f_acts, positive_color="red", min_value=0)
        visualizations.append(visualization)
        html_renders.append(str(visualization))

    stacked_html = '<div style="display: flex; flex-direction: column;">'
    for render in html_renders:
        stacked_html += '<div>' + render + '</div>'

    stacked_html += '</div>'

    return stacked_html, visualizations


def render_contexts_vis_sub(visualizations, topk=4):
    stacked_html = '<div style="display: flex; flex-direction: column;">'
    for i in range(topk):
        if i < len(visualizations):
            render = visualizations[i]
            stacked_html += '<div>' + str(render) + '</div>'
    stacked_html += "</div>"
    return stacked_html


# {fid : {”true_random_context”: {”string”: [], “activations”:[] }, "contexts":[], "activations":[] } } # should shuffle when we construct our list of list of strs in contexts, and activations.
def construct_questionnaire_dict(contexts, fid_sample, topk=4):
    question_dict = {}
    question_csv = {"fid": [], "true_random_context": []}
    for i in range(topk + 1):
        question_csv[f"context_str{i}"] = []

    # Set the seed value
    for fid in fid_sample:
        context = contexts[fid]
        context_strings = context["context_string"]
        context_f_acts = context["context_f_acts"]

        random_context, random_activations = get_random_context(fid, contexts)
        # get the random context
        true_random_context = {"context": random_context, "activations": random_activations, "context_str": " ".join(random_context)}
        contexts_list = []
        contexts_str_list = []
        activations_list = []
        for i in range(0, topk):
            contexts_list.append(context_strings[i])
            contexts_str_list.append(" ".join(context_strings[i]))
            activations_list.append(context_f_acts[i])

        contexts_list.append(random_context)
        activations_list.append(random_activations)
        contexts_str_list.append(" ".join(random_context))

        # Zip the lists together
        zipped_lists = list(zip(contexts_list, contexts_str_list, activations_list))
        # Shuffle the zipped list
        random.shuffle(zipped_lists)
        contexts_list, contexts_str_list, activations_list = zip(*zipped_lists)

        question_dict[fid] = {"true_random_context": true_random_context, "context_string": contexts_list, "context_f_acts": activations_list, "contexts_str_combined": contexts_str_list}
        question_csv["fid"].append(fid)
        question_csv["true_random_context"].append(" ".join(random_context))
        for i in range(topk + 1):
            question_csv[f"context_str{i}"].append(contexts_str_list[i])

    return question_dict, question_csv 
async def render_dictionary_features(contexts, baseline, dataset, topk=4, n=100):
    base_dir = os.path.join("figs", "emnlp_revision", dataset, baseline, "contexts_vis")
    
    # Create base directory if it doesn't exist
    os.makedirs(base_dir, exist_ok=True)

    # Set the seed value
    seed_value = 42
    random.seed(seed_value)
    all_fids = list(contexts.keys())
    fid_sample = set(random.sample(all_fids, n))
    for fid in fid_sample:
        strings = contexts[fid]["context_string"]
        if len(strings) < topk:
            fid_sample.remove(fid)
            newly_sampled_fid = random.sample(all_fids, 1)[0]
            while newly_sampled_fid == fid or len(contexts[newly_sampled_fid]["context_string"]) < topk or newly_sampled_fid in fid_sample:
                newly_sampled_fid = random.sample(all_fids, 1)[0]
            fid_sample.add(newly_sampled_fid)

    print("Finished Sampling FIDs with rules like greater than topk contexts available.")

    q_dict, question_csv = construct_questionnaire_dict(contexts, fid_sample, topk=topk)
    print("Finished Constructing Questionnaire Dictionary.")
  
    # save the questions csv, so we can verify later, and also return the exact text for each selection in the google form.
    pd.DataFrame(question_csv).to_csv(os.path.join(base_dir, "questionnaire.csv"), index=False)
    for fid in fid_sample:
        fid_dir = os.path.join(base_dir, "fid" + str(fid))
        os.makedirs(fid_dir, exist_ok=True)  # Create feature ID directory if it doesn't exist
        print(f"Feature ID: {fid}")
        context = contexts[fid]
        html = None 
        visualizations = None
        if baseline == "ICA":
            html, visualizations = render_contexts_ica(context)
        else:
            html, visualizations = render_contexts(context)
        all_contexts_path = os.path.join(fid_dir, "all_contexts.png")
        await render_html_to_image(html, all_contexts_path)
        print("Finished rendering all contexts.")
        
        generation_set = q_dict[fid]
        html = None
        visualizations = None
        if baseline == "ICA":
            html, visualizations = render_contexts_ica(generation_set)
        else:
            html, visualizations = render_contexts(generation_set)
        for i in range(len(visualizations)):
            if i < len(visualizations):
                top_individual_contexts_path = os.path.join(fid_dir, f"top_{i}_context.png")
                i_html = render_contexts_vis_sub([visualizations[i]], topk=1)
                await render_html_to_image(i_html, top_individual_contexts_path)
                print(f"Finished rendering top-{i} context.")

def load_dict_contexts_fast_baseline(dataset, batch_size, n_batches, baseline):
    dir = os.path.join("figs", "emnlp_revision", dataset, "dictionary_contexts")
    dir_path = os.path.join(dir, f"fast_bctxt_bs_{batch_size}_nb_{n_batches}_{baseline}.pkl")
    with open(dir_path, "rb") as file:
        dictionary_contexts = pickle.load(file)
    return dictionary_contexts #restore_dict(dictionary_contexts)

def restore_dict(data_dict):
    for key, value in data_dict.items():
        if isinstance(value, dict):
            data_dict[key] = restore_dict(value)
        elif isinstance(value, list):
            new_list = []
            for item in value:
                if isinstance(item, list):
                    if all(isinstance(x, float) for x in item):
                        new_list.append(torch.tensor(item, dtype=torch.float32))
                    elif all(isinstance(x, int) for x in item):
                        new_list.append(torch.tensor(item, dtype=torch.int64))
                    else:
                        new_list.append(item)
                else:
                    new_list.append(item)
            data_dict[key] = new_list
        elif isinstance(value, (float, int)):
            data_dict[key] = torch.tensor([value], dtype=torch.float32 if isinstance(value, float) else torch.int64)
    return data_dict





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
n= 100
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

print_gpu_memory_usage("After Model Load")

output_data_folder = f"figs/emnlp_revision/{dataset}/{baseline}/"
if baseline == "PCA":
    if os.path.exists(baseline_path):
        contexts = load_dict_contexts_fast_baseline(dataset, 16, None, baseline)
        asyncio.run(render_dictionary_features(contexts, baseline, dataset, topk=4, n=n))
        # plm_icd = lit_model.lm 
        # # since baseline is dense, no need for context_len
        # contexts = get_all_dictionary_contexts_baseline(test_loader, plm_icd, pca, text_transform, num_batches_dictionary, device, topk=20, context_len=context_len, buffer_size=100, sparse=False)
        # save_baseline_contexts(dataset, contexts, batch_size, num_batches_dictionary, baseline)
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
        contexts = load_dict_contexts_fast_baseline(dataset, 16, None, baseline)
        asyncio.run(render_dictionary_features(contexts, baseline, dataset, topk=4, n=n))
        # # ablation experiments
        # test_loader, text_encoder, label_transform, text_transform = get_interpret_objs(dataset, batch_size)
        # plm_icd = lit_model.lm 
        # # since baseline is dense, no need for context_len
        # contexts = get_all_dictionary_contexts_baseline(test_loader, plm_icd, ica, text_transform, num_batches_dictionary, device, topk=20, context_len=context_len, buffer_size=100, sparse=False)
        # save_baseline_contexts(dataset, contexts, batch_size, num_batches_dictionary, baseline)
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
        contexts = load_dict_contexts_fast_baseline(dataset, 16, None, baseline)
        asyncio.run(render_dictionary_features(contexts, baseline, dataset, topk=4, n=n))
        # num_batches = None # change here None- runs whole test set
        # plm_icd = lit_model.lm 
        # # since baseline is dense, no need for context_len
        # contexts = get_all_dictionary_contexts_baseline(test_loader, plm_icd, relu, text_transform, num_batches_dictionary, device, topk=20, context_len=context_len, buffer_size=100, sparse=False)
        # save_baseline_contexts(dataset, contexts, batch_size, num_batches_dictionary, baseline)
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
        contexts = load_dict_contexts_fast_baseline(dataset, 16, None, baseline)
        asyncio.run(render_dictionary_features(contexts, baseline, dataset, topk=4, n=n))
        # full ablation vs. full ablation with f_ids of just top class
        # plm_icd = lit_model.lm 
        # # since baseline is dense, no need for context_len
        # contexts = get_all_dictionary_contexts_baseline(test_loader, plm_icd, random_dict, text_transform, num_batches_dictionary, device, topk=20, context_len=context_len, buffer_size=100, sparse=False)
        # save_baseline_contexts(dataset, contexts, batch_size, num_batches_dictionary, baseline)
    else:
      print("Saving Random Dictionary!")
      random_dict = RandomDict(activation_size=cfg['d_mlp'])
      torch.save(random_dict, os.path.join(output_folder, "random.pt"))


# NOT A BASELINE
else:
    print("Generating for:", baseline)
    # plm_icd = lit_model.lm 
    contexts = load_dict_contexts_fast_baseline(dataset, 16, None, baseline)
    asyncio.run(render_dictionary_features(contexts, baseline, dataset, topk=4, n=n))
    # dictionary = lit_model.dictionary
    # # since baseline is dense, no need for context_len
    # contexts = get_all_dictionary_contexts_baseline(test_loader, plm_icd, dictionary, text_transform, num_batches_dictionary, device, topk=20, context_len=context_len, buffer_size=100, sparse=True)
    # save_baseline_contexts(dataset, contexts, batch_size, num_batches_dictionary, baseline)