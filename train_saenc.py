
from calendar import c
from httpx import get
import torch 
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os
import sys
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, parent_dir)
import lightning.pytorch as pl
from src.models.plm_icd import PLMICD
from lightning.pytorch.loggers import TensorBoardLogger
from lightning.pytorch.callbacks import ModelCheckpoint
from scripts.data import print_memory_usage, get_dask_datasets, get_original_datasets, LitDictionaryDataMemoryEfficient, print_gpu_memory_usage
from models.dictionary import SparseAutoEncoder, SPINEAutoEncoder, TiedSparseAutoEncoder, DTYPES, SparseAutoEncoderGG
from scripts.cli import *

def generate_prediction(logits):
    return torch.sigmoid(logits) > 0.35

def macro_f1_score_torch(targets, predictions, eps=1e-7):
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


def macro_f1_score_numpy(targets, predictions, eps=1e-7):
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
  precision = (predictions * targets).sum(axis=0) / (predictions.sum(axis=0) + eps)
  recall = (predictions * targets).sum(axis=0) / (targets.sum(axis=0) + eps)
  f1 = 2 * (precision * recall) / (precision + recall + eps)

  # Calculate macro-averaged F1 score.
  f1_score = f1.mean()

  return f1_score



# assume that hidden activations are already computed and that we processsed all of their chunks
# to only contain non-masked tokens
def compute_running_F1(running_metrics, eps=1e-9):
  running_sum = running_metrics["macro_f1"]["running_sum"]
  running_target_sum = running_metrics["macro_f1"]["running_target_sum"]
  running_pred_sum = running_metrics["macro_f1"]["running_pred_sum"]
  precision = running_sum / (running_pred_sum + eps)
  recall = running_sum / (running_target_sum + eps)
  f1 = 2 * (precision * recall) / (precision + recall + eps)
  return f1.mean().item()

def initialize_running_metrics(n_classes):
  return {
    "macro_f1": {
       "running_sum": torch.zeros(n_classes),
       "running_target_sum": torch.zeros(n_classes),
       "running_pred_sum": torch.zeros(n_classes)
    },
    "aenc_loss": 0,
    "logit_loss": 0,
    "avg_freq": 0
  }

def get_aggregated_metrics(running_metrics):
  scores = {}
  scores["Macro F1"] = compute_running_F1(running_metrics) 
  scores["Autoencoder Loss"] = running_metrics["aenc_loss"]
  scores["Reconstruction of Logits Loss"] = running_metrics["logit_loss"]
  # scores["Average Frequency of Feature"] = running_metrics["avg_freq"]
  return scores

def reconstruction_loss(original_logits, reconstructed_logits):
  loss_fxn = nn.L1Loss()
  return loss_fxn(reconstructed_logits, original_logits).item()

def get_validation_values(lm : PLMICD, dictionary : SparseAutoEncoder, input_ids, attention_mask):
  logits = lm(input_ids, attention_mask=attention_mask).detach() # could this be the problem?
  hidden_out = lm.get_hidden_output(input_ids, attention_mask=attention_mask)
  batch_size, num_chunks, chunk_size = input_ids.size()
  auto_encoder_loss, x_reconstruct, acts, l2_loss, l1_loss = dictionary(hidden_out.view(batch_size * num_chunks * chunk_size, -1))
  reconstructed_logits = lm.get_reconstructed_logits(x_reconstruct.view(batch_size, num_chunks * chunk_size, -1))
  return logits.detach(), reconstructed_logits.detach(), acts.detach(), auto_encoder_loss.detach().item() 

# Define your PyTorch Lightning module
class LitDictionaryLearningMemoryEfficient(pl.LightningModule):
  def __init__(self, cfg, plm_path : str , n_classes : int, type="L1",dataset="mimiciii_clean"):
      super(LitDictionaryLearningMemoryEfficient, self).__init__()
      # torch.cuda.set_device(cfg["gpu"])
      gpu_index = cfg["gpu"]
      device = torch.device(f"cuda:{gpu_index}" if torch.cuda.is_available() else "cpu")
      # Define your model architecture
      self.cfg = cfg
      self.dataset = dataset
      self.type = type
      print("hopefully loading into the right gpu omg:", device)
      self.dictionary = SparseAutoEncoder(cfg, device).float()
      if type == "SPINE":
        self.dictionary = SPINEAutoEncoder(cfg, device).float()
      elif type == "L1_TIED":
        self.dictionary = TiedSparseAutoEncoder(cfg, device).float()
      elif type == "L1_GG":
        self.dictionary = SparseAutoEncoderGG(cfg, device).float()
      self.lr = cfg["lr"]
      self.lm = PLMICD(n_classes, plm_path)
      self.lm.eval()
      self.n_classes = n_classes
      
     
      # don't train the model, it's already trained
      self.lm.load_state_dict(torch.load(f"files/model_checkpoints/{dataset}/plm-icd/best_model.pt", map_location=device)["model"])
      self.val_step_outputs = initialize_running_metrics(n_classes) # for validation metrics
      self.test_step_outputs = initialize_running_metrics(n_classes) # for test metrics
      # self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
      self.num_samples_since_activated = None
      if type == "L1_GG":
        self.num_samples_since_activated = torch.zeros(cfg["d_mlp"] * cfg["dict_mult"], dtype=int).to(device) # how many samples since each neuron was last activated?

    # feed in f_acts for efficiency
  def get_ablated_probability_difference(self, tokens, attention_mask, f_acts, f_id):
     # get feature activations
     #  f_acts = self.get_feature_activations(tokens, attention_mask)
     # get hidden output from the plm
     hidden_out = self.lm.get_hidden_output(tokens, attention_mask=attention_mask)
     # get the specific feature from the dictionary of that f_id
     f_vec = self.dictionary.get_dictionary_value(f_id)

     b,c,l,h = hidden_out.shape
     hidden_out = hidden_out.view(b*c*l, h) - f_acts[:,f_id].view(-1,1) * f_vec
     # subtract the feature and its activation from the hidden outputs
     # get the reconstructed p 
     hidden_out = hidden_out.view(b,c * l,h)
     reconstructed_logits = self.lm.get_reconstructed_logits(hidden_out)
     reconstructed_logits = torch.sigmoid(reconstructed_logits)
      # get the original p
     logits = torch.sigmoid(self.lm(tokens, attention_mask=attention_mask))
     # get the difference between the two
     return reconstructed_logits - logits  
  # 
  def get_feature_activations(self, tokens, attention_mask):
    # get hidden activations
    hidden_out = self.lm.get_hidden_output(tokens, attention_mask=attention_mask)
    b, n, c, h = hidden_out.size()
    # reshape to (b * n * c, c)
    hidden_out = hidden_out.view(b * n* c ,h)
    # get feature activations
  
    loss, x_reconstruct, acts, l2_loss, l1_loss = self.dictionary(hidden_out)
    return acts
  
    # if we ablate the feature i.e take it out, we should expect to see a drop in corresponding classes
  def get_ablated_logit_difference(self, tokens, attention_mask, f_id):
     # get feature activations
     f_acts = self.get_feature_activations(tokens, attention_mask)
     # get hidden output from the plm
     hidden_out = self.lm.get_hidden_output(tokens, attention_mask=attention_mask)
     # get the specific feature from the dictionary of that f_id
     f_vec = self.dictionary.get_dictionary_value(f_id)

     b,c,l,h = hidden_out.shape
     hidden_out = hidden_out.view(b*c*l, h) - f_acts[:,f_id].view(-1,1) * f_vec
     # subtract the feature and its activation from the hidden outputs
     # get the reconstructed logits 
     hidden_out = hidden_out.view(b,c * l,h)
     reconstructed_logits = self.lm.get_reconstructed_logits(hidden_out)
      # get the original logits
     logits = self.lm(tokens, attention_mask=attention_mask)
     # get the difference between the two
     return reconstructed_logits - logits # if negative, then there's a drop, if positive, we are predicting more!
  
  def get_ablated_probability_difference_baseline(self, tokens, attention_mask, baseline, f_acts, f_id):
     # get feature activations
     #  f_acts = self.get_feature_activations(tokens, attention_mask)
     # get hidden output from the plm
     hidden_out = self.lm.get_hidden_output(tokens, attention_mask=attention_mask)
     # get the specific feature from the dictionary of that f_id
     f_vec = baseline.get_dictionary_value(f_id).to(hidden_out.device)

     b,c,l,h = hidden_out.shape
     hidden_out = hidden_out.view(b*c*l, h) - f_acts[:,f_id].view(-1,1) * f_vec
     # subtract the feature and its activation from the hidden outputs
     # get the reconstructed p 
     hidden_out = hidden_out.view(b,c * l,h)
     reconstructed_logits = self.lm.get_reconstructed_logits(hidden_out.float())
     reconstructed_logits = torch.sigmoid(reconstructed_logits)
      # get the original p
     logits = torch.sigmoid(self.lm(tokens, attention_mask=attention_mask))
     # get the difference between the two
     return reconstructed_logits - logits  
  def get_ablated_logit_loss(self, logits, re_logits, targets):
     pass

  # we assume x is the encoded representation of the token list
  def forward(self, x):
      loss, x_reconstruct, acts, l2_loss, l1_loss  = self.dictionary(x)
      return loss, x_reconstruct.detach(), acts.detach(), l2_loss.detach(), l1_loss.detach()

  def training_step(self, batch, batch_idx):
      data, targets, attn_mask = batch.data, batch.targets, batch.attention_mask
      # print("HERE")
      b,c,nc = data.shape
      with torch.no_grad():
        plm_activations = self.lm.get_hidden_output(data, attention_mask=attn_mask).detach()

      # eliminate all the pads
      tokens_not_pad = data.flatten() != 1
      tokens_not_pad = torch.nonzero(tokens_not_pad).view(-1)
      plm_activations = plm_activations.view(b*c*nc, -1)[tokens_not_pad]
      L, d = plm_activations.shape
      n = 8096
      if L < n:
          n = L

      # Randomly sample for diverse token representation learning!
      indices = torch.randperm(L)[:n]
      plm_activations = plm_activations[indices]

  
      loss, x_reconstruct, acts, l2_loss, l1_loss = self.dictionary(plm_activations)
      # print("W_enc:", self.dictionary.W_enc.data.cpu().numpy().mean())

      self.log("L0_norm", (acts > 0).float().mean().item(), prog_bar=True, logger=True)
      self.log("autoencoder_train_loss", loss, prog_bar=True, logger=True)
      self.log("recon_loss:", l2_loss, prog_bar=True, logger=True)
      return loss

  
  # validation loader will be the raw text id + attn mask loader to icd code
  @torch.no_grad()
  def validation_step(self, batch, batch_idx):
      data, targets, attn_mask = batch.data, batch.targets, batch.attention_mask
      logits, re_logits, f_acts, aenc_loss = get_validation_values(self.lm, self.dictionary, data, attn_mask)
      self.val_step_outputs["macro_f1"]["running_sum"] += (targets * generate_prediction(re_logits)).sum(dim=0).cpu()
      self.val_step_outputs["macro_f1"]["running_target_sum"] += targets.sum(dim=0).cpu()
      self.val_step_outputs["macro_f1"]["running_pred_sum"] += generate_prediction(re_logits).sum(dim=0).cpu()
      self.val_step_outputs["aenc_loss"] += aenc_loss
      self.val_step_outputs["logit_loss"] += reconstruction_loss(logits, re_logits)
      self.log("val_loss", aenc_loss, prog_bar=True, logger=True)
      return aenc_loss
  
  def on_validation_epoch_end(self):
   
      scores = get_aggregated_metrics(self.val_step_outputs)
    
      for key, value in scores.items():
        self.log(f"val:{key}", value, prog_bar=True, logger=True, sync_dist=True)
      print(scores)
      self.val_step_outputs = initialize_running_metrics(self.n_classes) # reset again!
      print("Clearing Memory List!")
      print_memory_usage()

  @torch.no_grad()
  def test_step(self, batch, batch_idx):
    data, targets, attn_mask = batch.data, batch.targets, batch.attention_mask
    logits, re_logits, f_acts, aenc_loss = get_validation_values(self.lm, self.dictionary, data, attn_mask)
    self.test_step_outputs["macro_f1"]["running_sum"] += (targets.cuda() * generate_prediction(re_logits)).sum(dim=0).cpu()
    self.test_step_outputs["macro_f1"]["running_target_sum"] += targets.sum(dim=0).cpu()
    self.test_step_outputs["macro_f1"]["running_pred_sum"] += generate_prediction(re_logits).sum(dim=0).cpu()
    self.test_step_outputs["aenc_loss"] += aenc_loss
    self.test_step_outputs["logit_loss"] += reconstruction_loss(logits, re_logits)

    self.log("test_loss", aenc_loss, prog_bar=True, logger=True)
    return aenc_loss

  @torch.no_grad()
  def on_test_epoch_end(self):
   
    #scores = metrics.multilabel.multilabel_metrics_fn(labels, outputs, metrics=["accuracy", "hamming_loss", "f1_macro"])
    scores = get_aggregated_metrics(self.test_step_outputs)
   
    for key, value in scores.items():
      self.log(f"test:{key}", value, prog_bar=True, logger=True, sync_dist=True)
    print(scores)
    self.test_step_outputs = initialize_running_metrics(self.n_classes) # reset again!
  

  def configure_optimizers(self):
    # Define your optimizer (e.g., Adam optimizer)
    optimizer = torch.optim.AdamW(self.dictionary.parameters(), lr=self.lr, betas=(0,0.9999))
    return optimizer

  def get_feature_activations_baseline(self, tokens, attention_mask, baseline):
    # get hidden activations
    hidden_out = self.lm.get_hidden_output(tokens, attention_mask=attention_mask)
    b, n, c, h = hidden_out.size()
    # reshape to (b * n * c, c)
    hidden_out = hidden_out.view(b * n* c ,h)
    # get feature activations
    return baseline.encode(hidden_out)
  
  
def train_sparse_autoencoder_mem_efficient(lr, l1_coeff, gpu, dictionary_type, dataset, lit_data, asl=1, psl=1):
  print("TRAINING DICTIONARY")
  dict_cfg = {
      "seed": 49,
      "batch_size": 8192,
      "buffer_mult": 384,
      "lr": lr,
      "num_tokens": int(2e9),
      "l1_coeff": l1_coeff,
      "beta1": 0.9,
      "beta2": 0.99,
      "dict_mult": 8,
      "seq_len": 128,
      "d_mlp": 768,
      "enc_dtype":"fp32",
      "remove_rare_dir": False,
      "gpu": gpu,
      "n_classes": 3681,
      "asl_coeff": asl,
      "psl_coeff": psl,
      "reconstruction_loss_coeff": 1,
      "chunk_size": 128
  }

  # os.environ["CUDA_VISIBLE_DEVICES"] = str(dict_cfg["gpu"])
  # print("CUDA VISIBLE DEVICES:", os.environ["CUDA_VISIBLE_DEVICES"])
  n_classes = {"mimiciii_clean" : 3681, "mimiciv_icd9": 6150, "mimiciv_icd10" : 7942}
  torch.set_float32_matmul_precision('high')

  print("AENC L1 COEFF:", dict_cfg["l1_coeff"])
  print("AENC LR:", dict_cfg["lr"])
  print("AENC GPU:", dict_cfg["gpu"])
  print("AENC FEATURE SIZE:", dict_cfg["d_mlp"] * dict_cfg["dict_mult"])

  
  lit_model = LitDictionaryLearningMemoryEfficient(cfg=dict_cfg, 
                                    plm_path="RoBERTa-base-PM-M3-Voc-hf",
                                    n_classes=n_classes[dataset], type=dictionary_type, dataset=dataset)

  f_size = dict_cfg["d_mlp"] * dict_cfg["dict_mult"]

  checkpoint_callback = ModelCheckpoint(
    dirpath=f"/home/johnwu3/MIMIC_DictionaryLearning/medical-coding-reproducibility/experiments/emnlp/{dataset}/chkpts/{dictionary_type}",
    filename=f"best-chkpt-lr{lr}-l1{l1_coeff}-f{f_size}-{dataset}-{dictionary_type}",
    save_top_k=1,
    verbose=True,
    monitor="autoencoder_train_loss",
    mode="min"
  )


  max_epochs = 5
  version = f'{dataset}-{dict_cfg["batch_size"]}-{max_epochs}'

  if dictionary_type == "SPINE":
    checkpoint_callback = ModelCheckpoint(
      dirpath=f"/home/johnwu3/MIMIC_DictionaryLearning/medical-coding-reproducibility/experiments/emnlp/{dataset}/chkpts/{dictionary_type}",
      filename=f"best-chkpt-lr{lr}-asl{asl}-psl{psl}-f{f_size}-{dataset}-{dictionary_type}",
      save_top_k=1,
      verbose=True,
      monitor="autoencoder_train_loss",
      mode="min"
    )
    version = f'{dataset}-{dict_cfg["batch_size"]}-{max_epochs}-asl{asl}-psl{psl}'
  elif dictionary_type == "L1":
    version = f'{dataset}-{dict_cfg["batch_size"]}-{max_epochs}-l1{l1_coeff}'


  logger = TensorBoardLogger(save_dir=f"experiments/logs/{dataset}", version=version, name=f"mimic-dict-learning-lr-{lr}-l1-{l1_coeff}-f-{f_size}-{dataset}-T{max_epochs}-{dictionary_type}")
  
  trainer = pl.Trainer(logger=logger,
                        accelerator="gpu",
                        enable_checkpointing=True,
                        benchmark=True, 
                        max_epochs=max_epochs, 
                        callbacks=[checkpoint_callback], devices=[gpu])
  
  # print_memory_usage("After Start")
  
  
  print_gpu_memory_usage("----- Before Training -----")
  trainer.fit(lit_model, lit_data)
  # FUTURE WARNING TO MYSELF IF I EVER GET STUCK WITH GPU SHENANIGANS AGAIN, MAKE SURE TO EXPORT THE CUDA_VISIBLE_DEVICES VARIABLE BECAUSE NONE OF THE PYTHON BUILT-IN FUNCTIONS WORK!
  trainer.test(lit_model, lit_data)
  # load the data
  return lit_model

# MAIN
if __name__ == "__main__":
    # Parse arguments from centralized CLI
    args = parse_args()
    
    dataset = args.dataset if args.dataset else "mimiciii_clean"
    train_loader, val_loader, test_loader = get_original_datasets(dataset)
    print("Loaded Datasets:", dataset)
    
    lit_data = LitDictionaryDataMemoryEfficient( 
        train_loader=train_loader, 
        val_loader=val_loader, 
        test_loader=test_loader
    )

    for lr in [1e-3, 1e-6]:
        if args.type == "SPINE":
            for asl in [1]:
                for psl in [1]:
                    train_sparse_autoencoder_mem_efficient(
                        lr=lr, 
                        l1_coeff=0.00, 
                        gpu=args.gpu_id, 
                        dictionary_type=args.type, 
                        dataset=dataset, 
                        lit_data=lit_data, 
                        asl=asl, 
                        psl=psl
                    )
        elif args.type in ["L1", "L1_TIED", "L1_GG"]:
            for l1_coeff in [2e-5]:
                train_sparse_autoencoder_mem_efficient(
                    lr=lr, 
                    l1_coeff=l1_coeff, 
                    gpu=args.gpu_id, 
                    dictionary_type=args.type, 
                    dataset=dataset, 
                    lit_data=lit_data
                )
        else:
            print(f"ERROR: Invalid Dictionary Type: {args.type}!")