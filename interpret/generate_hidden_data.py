import logging
import math
import os
import numpy as np
import torch
import zarr
import dask.array as da
from scripts.data import print_memory_usage
from pathlib import Path
from src.models.plm_icd import PLMICD
import hydra
from omegaconf import OmegaConf
from rich.pretty import pprint
from reports.utils import f1_score_db_tuning

from src.data.data_pipeline import data_pipeline
from src.factories import (
    get_callbacks,
    get_dataloaders,
    get_datasets,
    get_lookups,
    get_lr_scheduler,
    get_metric_collections,
    get_model,
    get_optimizer,
    get_text_encoder,
    get_transform,
)
from src.trainer.trainer import Trainer
from src.utils.seed import set_seed

LOGGER = logging.getLogger(name=__file__)
LOGGER.setLevel(logging.INFO)

# mimiciv (wow)
# Minimum Token Len of a Batch: 6144
# Max Token Len of a Batch: 90112
def manual_number_of_tokens(dataloader):
    len = 0
    for batch_idx, batch in enumerate(dataloader):
        data, targets, attn_mask = batch.data, batch.targets, batch.attention_mask
        # print("here?")
        batch_size, n_chunks, chunk_size = data.size()
        len += batch_size * n_chunks * chunk_size
    return len 

def min_batch_token_len(dataloader):
    min_len = 10000000
    for batch_idx, batch in enumerate(dataloader):
        data, targets, attn_mask = batch.data, batch.targets, batch.attention_mask
        batch_size, n_chunks, chunk_size = data.size()
        if batch_size * n_chunks * chunk_size < min_len:
            min_len = batch_size * n_chunks * chunk_size
    return min_len

def max_batch_token_len(dataloader):
    min_len = 0
    for batch_idx, batch in enumerate(dataloader):
        data, targets, attn_mask = batch.data, batch.targets, batch.attention_mask
        batch_size, n_chunks, chunk_size = data.size()
        if batch_size * n_chunks * chunk_size > min_len:
            min_len = batch_size * n_chunks * chunk_size
    return min_len


def union_size(yhat, y, axis):
    #axis=0 for label-level union (macro). axis=1 for instance-level
    return np.logical_or(yhat, y).sum(axis=axis).astype(float)
def intersect_size(yhat, y, axis):
    #axis=0 for label-level union (macro). axis=1 for instance-level
    return np.logical_and(yhat, y).sum(axis=axis).astype(float)

# Some evaluation metrics
# accuracy across all classes
def macro_accuracy(yhat, y):
    num = intersect_size(yhat, y, 0) / (union_size(yhat, y, 0) + 1e-10)
    return np.mean(num)

def macro_precision(yhat, y):
    num = intersect_size(yhat, y, 0) / (yhat.sum(axis=0) + 1e-10)
    return np.mean(num)

def macro_recall(yhat, y):
    num = intersect_size(yhat, y, 0) / (y.sum(axis=0) + 1e-10)
    return np.mean(num)

def macro_f1(yhat, y):
    prec = macro_precision(yhat, y)
    rec = macro_recall(yhat, y)
    if prec + rec == 0:
        f1 = 0.
    else:
        f1 = 2*(prec*rec)/(prec+rec)
    return f1

# basically accuracy across each class
def micro_accuracy(yhatmic, ymic):
    return intersect_size(yhatmic, ymic, 0) / union_size(yhatmic, ymic, 0)


def micro_precision(yhatmic, ymic):
    return intersect_size(yhatmic, ymic, 0) / yhatmic.sum(axis=0)

def micro_recall(yhatmic, ymic):
    return intersect_size(yhatmic, ymic, 0) / ymic.sum(axis=0)


def micro_f1(yhatmic, ymic):
    prec = micro_precision(yhatmic, ymic)
    rec = micro_recall(yhatmic, ymic)
    if np.sum(prec + rec) == 0:
        f1 = 0.
    else:
        f1 = 2*(prec*rec)/(prec+rec)
    return f1

def multilabel_f1_score(targets, predictions, eps=1e-7):
  """
  Computes the multilabel F1 score.

  Args:
    targets: A tensor of shape (n_samples, n_classes) representing the ground truth labels.
    predictions: A tensor of shape (n_samples, n_classes) representing the predicted labels.
    eps: A small constant for numerical stability.

  Returns:
    The average F1 score across all classes.
  """

  # Calculate precision, recall, and F1 score for each class.
  precision = (predictions * targets).sum(dim=0) / (predictions.sum(dim=0) + eps)
  recall = (predictions * targets).sum(dim=0) / (targets.sum(dim=0) + eps)
  f1 = 2 * (precision * recall) / (precision + recall + eps)

  # Calculate macro-averaged F1 score.
  f1_score = f1.mean()

  return f1_score

def get_hidden_output_dataset(dataloader, model, device, path, number_of_tokens, block_size = 200000):
        print("Generating npz Dataset for:", path)  
        # get baby dataset
        train_tokens_to_save = None # save in different files maybe.
        train_hidden_outputs = None
        # train_attn_mask = []
        # print("here??")
        og_memory_usage = 0
      

        zarr_tokens = zarr.open(path + "_tokens.zarr", mode='w', shape=(number_of_tokens,), chunks=(block_size,))
        zarr_hidden_outputs = zarr.open(path + "_hidden_outputs.zarr", mode='w', shape=(number_of_tokens, 768), chunks=(block_size,768))
        start = 0
        for batch_idx, batch in enumerate(dataloader):
            data, targets, attn_mask = batch.data, batch.targets, batch.attention_mask
            # print("here?")
            batch_size, n_chunks, chunk_size = data.size()
            outputs = model.get_hidden_output(data.to(device), attn_mask.to(device)).detach().cpu()
            
            nTokens = batch_size * n_chunks * chunk_size
            outputs = outputs.view(nTokens, -1).numpy()
            
            # train_hidden_outputs.append(outputs.view(batch_size * n_chunks * chunk_size, -1)) # all the activation vectors
            data = data.view(nTokens).numpy() # save the corresponding tokens
            zarr_tokens[start:start+nTokens] = data
            zarr_hidden_outputs[start:start+nTokens] = outputs
            start+=nTokens
            # train_attn_mask.append(attn_mask.view(batch_size * n_chunks * chunk_size)) # so we know what matters in each token list
            if batch_idx == 0:
                og_memory_usage = print_memory_usage("Original Memory Usage:")
                # train_hidden_outputs = da.concatenate([train_hidden_outputs, outputs], axis=0)
                # train_tokens_to_save = da.concatenate([train_tokens_to_save, data], axis=0)
            if print_memory_usage() > og_memory_usage * 2:
                print("Memory Usage Exceeded 2x Original Memory Usage")
                print(f"Current GPU memory usage: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
                exit(-1)
            # print(f"Current GPU memory usage: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
            
            allocated = torch.cuda.memory_allocated()
            cached = torch.cuda.memory_cached()
            print(f"Allocated memory: {allocated / 1e9} GB")
            print(f"Cached memory: {cached / 1e9} GB")

            if batch_idx % 100 == 0:
                print("Batch Idx:", batch_idx)
                


        # train_tokens_to_save = torch.cat(train_tokens_to_save, dim=0).squeeze()
        # train_hidden_outputs = torch.cat(train_hidden_outputs, dim=0).squeeze()
        # train_attn_mask = torch.cat(train_attn_mask, dim=0).squeeze()
        
        # # convert to numpy to save space.
        # train_tokens_to_save = train_tokens_to_save.cpu().numpy()
        # train_hidden_outputs = train_hidden_outputs.cpu().numpy()
        # train_attn_mask = train_attn_mask.cpu().numpy()
        # print(train_tokens_to_save.shape)
        # print(train_hidden_outputs.shape)
        # print(train_attn_mask.shape)
        
        # np.savez(path, tokens = train_tokens_to_save, hidden_outputs = train_hidden_outputs, attn_masks = train_attn_mask)

def deterministic() -> None:
    """Run experiment deterministically. There will still be some randomness in the backward pass of the model."""
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"

    import torch

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg: OmegaConf) -> None:
    print(cfg)
    # exit(0)
    if cfg.deterministic:
        deterministic()
    else:
        import torch

    set_seed(cfg.seed)

    # Check if CUDA_VISIBLE_DEVICES is set
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        if cfg.gpu != -1 and cfg.gpu is not None and cfg.gpu != "":
            os.environ["CUDA_VISIBLE_DEVICES"] = (
                ",".join([str(gpu) for gpu in cfg.gpu])
                if isinstance(cfg.gpu, list)
                else str(cfg.gpu)
            )

        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = ""

    # torch.cuda.set_device(0)
    gpu_index = cfg.gpu
    # print(gpu_index)
    # device = torch.device(f"cuda:{gpu_index}" if torch.cuda.is_available() else "cpu")
    print("# of cuda available", torch.cuda.device_count())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    pprint(f"Device: {device}")
    pprint(f"CUDA_VISIBLE_DEVICES: {os.environ['CUDA_VISIBLE_DEVICES']}")
    print(f"Data: {cfg.data.dir}")
    what_data = os.path.split(cfg.data.dir)[-1]
    print(what_data)
    # print(cfg)
    # exit(0)
    data = data_pipeline(config=cfg.data)
    print("Herro Dataloaded!")
    text_encoder = get_text_encoder(
        config=cfg.text_encoder, data_dir=cfg.data.dir, texts=data.get_train_documents
    )
    print("Text Encoder Loaded!")
    label_transform = get_transform(
        config=cfg.label_transform,
        targets=data.all_targets,
        load_transform_path=cfg.load_model,
    )
    print("Label Transform Loaded!")
    print("Text Transform:", cfg.text_transform)
    print("Load Model:", cfg.load_model)
    text_transform = get_transform(
        config=cfg.text_transform,
        texts=data.get_train_documents,
        text_encoder=text_encoder,
        load_transform_path=cfg.load_model,
    )
    print("Text Transform!")
    data.truncate_text(cfg.data.max_length)
    data.transform_text(text_transform.batch_transform)

    lookups = get_lookups(
        config=cfg.lookup,
        data=data,
        label_transform=label_transform,
        text_transform=text_transform,
    )
    print("Look ups loaded!")
    model = get_model(
        config=cfg.model, data_info=lookups.data_info, text_encoder=text_encoder
    )
    print("We got the model, but...")
    print(device)
    model.to(device)
    print("Model Loaded")
    # print data info
    pprint(lookups.data_info)

    metric_collections = get_metric_collections(
        config=cfg.metrics,
        number_of_classes=lookups.data_info["num_classes"],
        code_system2code_indices=lookups.code_system2code_indices,
        split2code_indices=lookups.split2code_indices,
    )
    print("Metrics Loaded")
    datasets = get_datasets(
        config=cfg.dataset,
        data=data,
        text_transform=text_transform,
        label_transform=label_transform,
        lookups=lookups,
    )
    print("Datasets Loaded")
    dataloaders = get_dataloaders(config=cfg.dataloader, datasets_dict=datasets)
    print("Generating Dataloaders")
    optimizer = get_optimizer(config=cfg.optimizer, model=model)
    accumulate_grad_batches = int(
        max(cfg.dataloader.batch_size / cfg.dataloader.max_batch_size, 1)
    )
    num_training_steps = (
        math.ceil(len(dataloaders["train"]) / accumulate_grad_batches)
        * cfg.trainer.epochs
    )
    lr_scheduler = get_lr_scheduler(
        config=cfg.lr_scheduler,
        optimizer=optimizer,
        num_training_steps=num_training_steps,
    )
    callbacks = get_callbacks(config=cfg.callbacks)
    # model_path = "/home/johnwu3/MIMIC_DictionaryLearning/medical-coding-reproducibility/RoBERTa-base-PM-M3-Voc-hf"
    # model = PLMICD(num_classes=3681, model_path)
    print("LOADING BEST MODEL!")
    # torch.cuda.set_device(7)
    model.load_state_dict(torch.load(f"files/model_checkpoints/{what_data}/plm-icd/best_model.pt")["model"])
    
    # model.load_state_dict(torch.load("/data/jw3/dictionary_learning_mimic3_clean/plm_icd.pt"))
    # print(model.num_classes)
    # print(model.model_path)
    # # print(callbacks)
    # trainer = Trainer(
    #     config=cfg,
    #     data=data,
    #     model=model,
    #     optimizer=optimizer,
    #     dataloaders=dataloaders,
    #     metric_collections=metric_collections,
    #     callbacks=callbacks,
    #     lr_scheduler=lr_scheduler,
    #     lookups=lookups,
    #     accumulate_grad_batches=accumulate_grad_batches,
    # ).to(device)
    # trainer.epochs = 0

    # if cfg.load_model:
    #     print("TRAINED MODEL LOADED!")
    #     trainer.experiment_path = Path(cfg.load_model)
    #     trainer.epochs = 0

    print("Dataloaders Inspected")
    print(dataloaders)
    # print("saving model!!!")
    # print(trainer.model)
    

    # torch.save(trainer.model.state_dict(), "/data/jw3/dictionary_learning_mimic3_clean/plm_icd.pt")

    # make sure to validate, this model replicates the experiment in the paper.

    # trainer.fit()
    # model = trainer.model
    train_loader = dataloaders['train']
    # for idx, batch in enumerate(train_loader[:500]):

    val_loader = dataloaders['val']
    train_val = dataloaders['train_val']
    test = dataloaders['test']
    print("Length of Train Loader:", len(train_loader))
    print("Length of Val:", len(val_loader))
    print("Length of Train_Val", len(train_val))
    print("Length of Test:", len(test))

    first_batch = next(iter(train_loader))
    # data, targets, attention_mask = batch.data, batch.targets, batch.attention_mask
    data, targets, attn_mask = first_batch.data, first_batch.targets, first_batch.attention_mask
    
    # mimic3_clean
    # get_hidden_output_dataset(train_loader, model, device, "/data/jw3/dictionary_learning_mimic3_clean/train.npz")
    # get_hidden_output_dataset(val_loader, model, device, "/data/jw3/dictionary_learning_mimic3_clean/val.npz")
    # get_hidden_output_dataset(test, model, device, "/data/jw3/dictionary_learning_mimic3_clean/test.npz")
    # get_hidden_output_dataset(train_val, model, device, "/data/jw3/dictionary_learning_mimic3_clean/train_val.npz")

    #mimic4_icd9 
    # min_len = min_batch_token_len(train_loader)
    # print("Minimum Token Len of a Batch:", min_len)
    # max_len = max_batch_token_len(train_loader)
    # print("Max Token Len of a Batch:", max_len)
    mimic4_total_num_tokens = 280719360
    if what_data == "mimiciv_icd10":
        mimic4_total_num_tokens = 176491008
    print("alleged total num of tokens:", mimic4_total_num_tokens)
    print("actual total num of tokens:", manual_number_of_tokens(train_loader))
    get_hidden_output_dataset(train_loader, model, device, f"/data/jw3/dictionary_learning/{what_data}/train", number_of_tokens= mimic4_total_num_tokens)
    # get_hidden_output_dataset(val_loader, model, device, f"/data/jw3/dictionary_learning/{what_data}/val")
    # get_hidden_output_dataset(test, model, device, f"/data/jw3/dictionary_learning/{what_data}/test")
    # get_hidden_output_dataset(train_val, model, device, f"/data/jw3/dictionary_learning/{what_data}/train_val")


    # print(torch.sort(data[0,0]).shape)
    # print(torch.sort(data[0,1]).shape)
    # test = torch.sort(data[0,0]).values == torch.sort(data[0,1]).values
    # print(test)
    # print("Proportion of Number of The Same Tokens:", test.sum() / data.size()[2])
    # logits = []
    # targets_eval = []
    
    # all_tokens = []
    # for batch in val_loader:
    #     data, targets, attn_mask = batch.data, batch.targets, batch.attention_mask
    #     all_tokens.append(data.view(-1))
    # all_tokens = torch.cat(all_tokens, dim=0).squeeze()
    # num_unique = torch.unique(all_tokens).shape[0]
    # print("Number of Unique Tokens:", num_unique)
    # print("Number of Total Tokens:", all_tokens.shape[0])

    # model.eval()
    # for batch in test:
    #     data = batch.data
    #     targets = batch.targets
    #     attention_mask = batch.attention_mask
    #     outputs = model(data.to(device), attention_mask.to(device)).detach().cpu()
    #     logits.append(outputs.detach().cpu())
    #     targets_eval.append(targets.detach().cpu())
    #     # memory_allocated = torch.cuda.memory_allocated()
    #     # print(f"Memory allocated: {memory_allocated / 1e9:.2f} GB") 

    # print("model num_classes:", model.num_classes)
    # logits = torch.cat(logits, dim=0)
    # targets_eval = torch.cat(targets_eval, dim=0)   
    # logits = torch.sigmoid(logits)
    # logits = logits > 0.5
    # print(targets[0])
    # print("Logits Shape:", logits.shape)
    # print("Targets Shape:", targets_eval.shape)
    # # f1 = macro_f1(logits.numpy(), targets_eval.numpy())
    # f1 = multilabel_f1_score(targets_eval, logits)
    # print("macro_f1:", f1)


    # print("micro_f1:", micro_f1(logits.numpy(), targets_eval.numpy()))
    # best_f1, best_db = f1_score_db_tuning(logits, targets_eval, average="micro", type="single")
    # print("Best F1:", best_f1)

    # first_batch = next(iter(train_loader))
    # # data, targets, attention_mask = batch.data, batch.targets, batch.attention_mask
    # data, targets, attn_mask = first_batch.data, first_batch.targets, first_batch.attention_mask
    # print(attn_mask.shape)
    # print(data.shape)
    # print(text_transform.inverse_transform(data[0,0,:]))
    # print(model(data.to(device), attn_mask.to(device)).shape)
    # outputs = model.get_hidden_output(data.to(device), attn_mask.to(device))
    # print("hidden_out", outputs.shape)
    # second_batch = next(iter(train_loader))
    # data, targets, attn_mask = second_batch.data, second_batch.targets, second_batch.attention_mask
    # print(data.shape)
    
    # # take all inputs across all datasets and just save their hidden outputs for each dataset
    # train_tokens_to_save = [] # save in different files maybe.
    # train_hidden_outputs = []
    # train_attn_mask = []
    # # print("here??")
    # for batch in train_loader:
    #     data, targets, attn_mask = batch.data, batch.targets, batch.attention_mask
    #     # print("here?")
    #     outputs = model.get_hidden_output(data.to(device), attn_mask.to(device)).detach().cpu()
    #     train_hidden_outputs.append(outputs)
    #     train_tokens_to_save.append(data) # save the corresponding tokens
    #     train_attn_mask.append(attn_mask) # so we know what matters in each token list

    
   
    # for batch in train_val:
    #     data, targets, attn_mask = batch.data, batch.targets, batch.attention_mask
    #     outputs = model.get_hidden_output(data.to(device), attn_mask.to(device)).detach().cpu()
    #     train_hidden_outputs.append(outputs)
    #     train_tokens_to_save.append(data) # save the corresponding tokens
    #     train_attn_mask.append(attn_mask) # so we know what matters in each token list
    
    # train_tokens_to_save = torch.cat(train_tokens_to_save, dim=0).squeeze()
    # train_hidden_outputs = torch.cat(train_hidden_outputs, dim=0).squeeze()
    # train_attn_mask = torch.cat(train_attn_mask, dim=0).squeeze()
    # print(train_tokens_to_save.shape)
    # print(train_hidden_outputs.shape)
    # print(train_attn_mask.shape)
    # # convert to numpy to save space.
    # train_tokens_to_save = train_tokens_to_save.cpu().numpy()
    # train_hidden_outputs = train_hidden_outputs.cpu().numpy()
    # train_attn_mask = train_attn_mask.cpu().numpy()
    # np.savez("/data/jw3/dictionary_learning_mimic3_clean/train.npz", tokens = train_tokens_to_save, hidden_outputs = train_hidden_outputs, attn_masks = train_attn_mask)

    # val_tokens_to_save = [] # save in different files maybe.
    # val_hidden_outputs = []
    # val_attn_mask = []
    # for batch in val_loader:
    #     data, targets, attn_mask = batch.data, batch.targets, batch.attention_mask
    #     outputs = model.get_hidden_output(data.to(device), attn_mask.to(device)).detach().cpu()
    #     val_hidden_outputs.append(outputs)
    #     val_tokens_to_save.append(data)
    #     val_attn_mask.append(attn_mask)
    
    # val_tokens_to_save = torch.cat(val_tokens_to_save, dim=0).squeeze()
    # val_hidden_outputs = torch.cat(val_hidden_outputs, dim=0).squeeze()
    # val_attn_mask = torch.cat(val_attn_mask, dim=0).squeeze()
    # print(val_tokens_to_save.shape)
    # print(val_hidden_outputs.shape)
    # print(val_attn_mask.shape)
    # # convert to numpy to save space.
    # val_tokens_to_save = val_tokens_to_save.cpu().numpy()
    # val_hidden_outputs = val_hidden_outputs.cpu().numpy()
    # val_attn_mask = val_attn_mask.cpu().numpy()

    # np.savez("/data/jw3/dictionary_learning_mimic3_clean/val.npz", tokens = val_tokens_to_save, hidden_outputs = val_hidden_outputs, attn_masks = val_attn_mask)

    # test_tokens_to_save = []
    # test_hidden_outputs = []
    # test_attn_mask = []
    # for batch in test:
    #     data, targets, attn_mask = batch.data, batch.targets, batch.attention_mask
    #     outputs = model.get_hidden_output(data.to(device), attn_mask.to(device))
    #     test_hidden_outputs.append(outputs)
    #     test_tokens_to_save.append(data)
    #     test_attn_mask.append(attn_mask)

    # test_tokens_to_save = torch.cat(test_tokens_to_save, dim=0).squeeze()
    # test_hidden_outputs = torch.cat(test_hidden_outputs, dim=0).squeeze()
    # test_attn_mask = torch.cat(test_attn_mask, dim=0).squeeze()
    # print(test_tokens_to_save.shape)
    # print(test_hidden_outputs.shape)
    # print(test_attn_mask.shape)
    # # convert to numpy to save space.
    # test_tokens_to_save = test_tokens_to_save.cpu().numpy()
    # test_hidden_outputs = test_hidden_outputs.cpu().numpy()
    # test_attn_mask = test_attn_mask.cpu().numpy()


    # np.savez("/data/jw3/dictionary_learning_mimic3_clean/test.npz", tokens = test_tokens_to_save, hidden_outputs = test_hidden_outputs, attn_masks = test_attn_mask)

    #

    

    # use the 
    # model = trainer.model 
    

if __name__ == "__main__":
    main()  # pylint: disable=no-value-for-parameter
