import torch 
import pandas as pd
import os 
import pickle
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


def save_dictionary_contexts_fast(dataset, dictionary_contexts, batch_size, n_batches):
    dictionary_contexts = convert_dict(dictionary_contexts)
    dir = os.path.join("experiments", "dict_att", dataset, "dictionary", "dictionary_contexts")
    dir_path = os.path.join(dir, f"fast_dctxt_bs_{batch_size}_nb_{n_batches}.pkl")
    ensure_directory_exists(dir)
    with open(dir_path, "wb") as file:
        pickle.dump(dictionary_contexts, file)

def load_baseline_contexts_fast(dataset, batch_size, n_batches, baseline):
    dir = os.path.join("experiments", "dict_att", dataset, "dictionary", "baseline_contexts")
    dir_path = os.path.join(dir, f"fast_bctxt_bs_{batch_size}_nb_{n_batches}_{baseline}.pkl")
    with open(dir_path, "rb") as file:
        baseline_contexts = pickle.load(file)
    return restore_dict(baseline_contexts)

def load_baseline_contexts_df(dataset, baseline):
    path = f"experiments/dict_att/{dataset}/dictionary/questions/sample_filtered_{baseline}_questions.csv"
    return pd.read_csv(path)

def save_dictionary_contexts_fast(dataset, dictionary_contexts, batch_size, n_batches):
    dictionary_contexts = convert_dict(dictionary_contexts)
    dir = os.path.join("experiments", "dict_att", dataset, "dictionary", "dictionary_contexts")
    dir_path = os.path.join(dir, f"fast_dctxt_bs_{batch_size}_nb_{n_batches}.pkl")
    ensure_directory_exists(dir)
    with open(dir_path, "wb") as file:
        pickle.dump(dictionary_contexts, file)

def load_dict_contexts_fast(dataset, batch_size, n_batches):
    dir = os.path.join("experiments", "dict_att", dataset, "dictionary", "dictionary_contexts")
    dir_path = os.path.join(dir, f"fast_dctxt_bs_{batch_size}_nb_{n_batches}.pkl")
    with open(dir_path, "rb") as file:
        dictionary_contexts = pickle.load(file)
    return restore_dict(dictionary_contexts)