import os
import sys
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, parent_dir)
import torch
import pandas as pd
from sentence_transformers import SentenceTransformer, util
from torch.nn.functional import cosine_similarity
import itertools
import pickle

def load_dict_contexts_fast_baseline(dataset, batch_size, n_batches, baseline):
    dir = os.path.join("figs", "emnlp_revision", dataset, "dictionary_contexts")
    dir_path = os.path.join(dir, f"fast_bctxt_bs_{batch_size}_nb_{n_batches}_{baseline}.pkl")
    with open(dir_path, "rb") as file:
        dictionary_contexts = pickle.load(file)
    return dictionary_contexts

baseline_order = ["L1", "SPINE", "ICA", "PCA", "RELU", "RANDOM", "LAAT"]
sentence_transformer = SentenceTransformer('sentence-transformers/all-mpnet-base-v2')

# Move the model to GPU if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
sentence_transformer = sentence_transformer.to(device)
topks = [2,4,10]
def similarity_experiment(sentence_transformer, baseline_order, topks):
    dataframe_dict = {"topk":topks}
    for baseline in baseline_order:
        dataframe_dict[baseline] = []
    for topk in topks:
        for baseline in baseline_order:
            dictionary_contexts = load_dict_contexts_fast_baseline("mimiciii_clean", 16, None, baseline)
            avg_cosine_similarity = 0
            total_cosine_compared = 0
            for f_id, context in dictionary_contexts.items():
                print(len(context["context_string"]))
                if len(context["context_string"]) > topk -1:
                    str_tokens = context["context_string"][:topk]
                    activations = context["context_f_acts"][:topk]
                    # if baseline is L1 and SPINE, eliminate all zero activation tokens
                    if baseline == "L1" or baseline == "SPINE":
                        new_str_tokens = []
                        for i in range(len(str_tokens)):
                            new_str_token = []
                            for t in range(len(str_tokens[i])):
                                if activations[i][t] != 0:
                                    new_str_token.append(str_tokens[i][t])
                            new_str_tokens.append(new_str_token)
                        str_tokens = new_str_tokens
                    else: # let's just take the topk activation tokens
                        new_str_tokens = []
                        for i in range(len(str_tokens)): # top 1 tokens per context maybe
                            # get indices of topk activations
                            token_acts = torch.tensor(activations[i])
                            token_idxs = torch.sort(token_acts, descending=True).indices[:1]
                            new_str_token = []
                            for idx in token_idxs:
                                new_str_token.append(str_tokens[i][idx])
                            new_str_tokens.append(new_str_token)
                        str_tokens = new_str_tokens
                        print(str_tokens)

                    all_combos = list(itertools.combinations(str_tokens, 2))

                    token_pairs = []
                    for token1, token2 in all_combos:
                        token1 = " ".join(token1)
                        token2 = " ".join(token2)
                        token_pairs.append((token1, token2))
                    # print(f_id)
                    # Encode token pairs in parallel using GPU
                    token_pairs_flat = []
                    for pair in token_pairs:
                        for token in pair:
                            token_pairs_flat.append(token)
                    embeddings = sentence_transformer.encode(token_pairs_flat, convert_to_tensor=True, show_progress_bar=False)
                    embeddings = embeddings.view(len(token_pairs), 2, -1)

                    # Compute cosine similarities using GPU
                    cosine_similarities = cosine_similarity(embeddings[:, 0], embeddings[:, 1])
                    avg_cosine_similarity += cosine_similarities.sum().item()
                    total_cosine_compared += len(token_pairs)

            print("Total Number of F-IDs Inspected:", len(dictionary_contexts))
            avg_cosine_similarity /= total_cosine_compared
            dataframe_dict[baseline].append(avg_cosine_similarity)
            print(baseline)
            print(avg_cosine_similarity)
    return pd.DataFrame(dataframe_dict)
df = similarity_experiment(sentence_transformer, baseline_order, topks)
save_path = os.path.join("figs", "emnlp_revision", "mimiciii_clean", "similarity_experiment_laat.csv")
df.to_csv(save_path)