import torch 
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init
from dictionary_learning.dictionary import Dictionary, AutoEncoder
from dictionary_learning.training import sae_loss
DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}

def init_weights(m):
    if isinstance(m, nn.Linear):
        init.kaiming_uniform_(m.weight, nonlinearity='relu')

class TiedSparseAutoEncoder(nn.Module):
    def __init__(self, cfg, device='cpu'):
        super().__init__()
        d_hidden = cfg["d_mlp"] * cfg["dict_mult"]
        d_mlp = cfg["d_mlp"]
        l1_coeff = cfg["l1_coeff"]
        dtype = DTYPES[cfg["enc_dtype"]]
        torch.manual_seed(cfg["seed"])
        self.W_enc = nn.Parameter(torch.nn.init.kaiming_uniform_(torch.empty(d_mlp, d_hidden, dtype=dtype))).to(device)
        self.b_enc = nn.Parameter(torch.zeros(d_hidden, dtype=dtype)).to(device)
        self.b_dec = nn.Parameter(torch.zeros(d_mlp, dtype=dtype))

        # self.W_dec.data[:] = self.W_dec / self.W_dec.norm(dim=-1, keepdim=True)

        self.d_hidden = d_hidden
        self.l1_coeff = l1_coeff

        self.to("cuda")

    def get_dictionary_value(self, id):
        return self.W_enc.data[:,id]
    
    # anthropic training forwarding
    def forward(self, x):
        # print(x)
        # print(self.b_dec)
        x_cent = x - self.b_dec
        acts = F.relu(x_cent @ self.W_enc + self.b_enc)
        x_reconstruct = acts @ self.W_enc.T + self.b_dec

        l2_loss = (x_reconstruct.float() - x.float()).pow(2).sum(-1).mean(0)
        l1_loss = self.l1_coeff * (acts.float().abs().sum())
        loss = l2_loss + l1_loss
        return loss, x_reconstruct, acts, l2_loss, l1_loss



class SPINEAutoEncoder(nn.Module):
    def __init__(self, cfg, device='cpu', sparsity_target=0.01):
        super().__init__()
        d_hidden = cfg["d_mlp"] * cfg["dict_mult"]
        d_mlp = cfg["d_mlp"]
        # l1_coeff = cfg["l1_coeff"]
        asl_coeff = cfg["asl_coeff"]
        psl_coeff = cfg["psl_coeff"]
        self.encoder = nn.Linear(d_mlp, d_hidden)
        self.decoder = nn.Linear(d_hidden, d_mlp)
        self.apply(init_weights)  # Initialize weights with Kaiming uniform 

        self.d_mlp = d_mlp
        self.d_hidden = d_hidden
        self.asl_coeff = asl_coeff
        self.psl_coeff = psl_coeff
        self.sparsity_target = sparsity_target
    
    # acts: N x f 
    # average of the batch's activations for each activation
    # clamp the values to be positive
    # square them and sum them up. 
    # this guy makes the f values small 
    def average_sparsity_loss(self, acts):
        # clamp all values to be positive
        return (acts.mean(0) - self.sparsity_target).clamp(min=0).pow(2).sum()
    
    # this guy here enforces sparsity of f.
    def partial_sparsity_loss(self, acts):
        return (acts * (1- acts)).sum(1).mean()
    #
    def encode(self, x):
        return F.relu(self.encoder(x)).clamp(max=1) # cap-relu, just a relu function capped at 1.

    def decode(self, f):
        return self.decoder(f)

    # Spine Training
    def forward(self, x, denoising=False, std = None):
        # 0 mean denoising 
        noise = 0
        if denoising:
            noise = torch.normal(0, std, size=x.size()).to(x.device)
        # cap the activations at 1
        acts = self.encode(x + noise)
        x_reconstruct = self.decode(acts)

        l2_loss = (x_reconstruct.float() - x.float()).pow(2).sum(-1).mean(0)

        # l1_loss = self.l1_coeff * (acts.float().abs().sum())
        l1_loss = self.asl_coeff * self.average_sparsity_loss(acts) + self.psl_coeff * self.partial_sparsity_loss(acts)
        loss = l2_loss + l1_loss 
        return loss, x_reconstruct, acts, l2_loss, l1_loss
    
    def get_dictionary_value(self, id):
        return self.decoder.weight.T[id]
    
    def get_dictionary_matrix(self):
        return self.decoder.weight.T
    
# # need to make sure to enforce positive activations in sparse autoencoding
# class SPINEAutoEncoder(nn.Module):
#     def __init__(self, cfg, device='cpu', sparsity_target=0.15):
#         super().__init__()
#         d_hidden = cfg["d_mlp"] * cfg["dict_mult"]
#         d_mlp = cfg["d_mlp"]
#         # l1_coeff = cfg["l1_coeff"]
#         asl_coeff = cfg["asl_coeff"]
#         psl_coeff = cfg["psl_coeff"]
#         dtype = DTYPES[cfg["enc_dtype"]]
#         torch.manual_seed(cfg["seed"])
#         self.W_enc = nn.Parameter(torch.nn.init.kaiming_uniform_(torch.empty(d_mlp, d_hidden, dtype=dtype))).to(device)
#         self.W_dec = nn.Parameter(torch.nn.init.kaiming_uniform_(torch.empty(d_hidden, d_mlp, dtype=dtype))).to(device)
#         self.b_enc = nn.Parameter(torch.zeros(d_hidden, dtype=dtype)).to(device)
#         self.b_dec = nn.Parameter(torch.zeros(d_mlp, dtype=dtype)).to(device)

#         self.W_dec.data[:] = self.W_dec / self.W_dec.norm(dim=-1, keepdim=True)

#         self.d_hidden = d_hidden
#         # self.l1_coeff = l1_coeff
#         self.asl_coeff = asl_coeff
#         self.psl_coeff = psl_coeff
#         self.sparsity_target = sparsity_target
#         # self.to("cuda")
#         for param in self.parameters():
#             param.requires_grad = True
    

#     def average_sparsity_loss(self, acts):
#         # clamp all values to be positive
#         return (acts.mean(0) - self.sparsity_target).clamp(min=0).pow(2).sum()
    
#     def partial_sparsity_loss(self, acts):
#         return (acts * (1- acts)).sum(1).mean()

#     def encode(self, x):
#         return F.relu(x @ self.W_enc + self.b_enc).clamp(max=1)
    
#     # we can modify each f here.
#     def decode(self, f):
#         return f @ self.W_dec + self.b_dec
#     # Spine Training
#     def forward(self, x):
#         # print(x)
#         # print(self.b_dec)
#         x_cent = x - self.b_dec
#         # cap the activations at 1
#         acts = F.relu(x_cent @ self.W_enc + self.b_enc).clamp(max=1)
#         x_reconstruct = acts @ self.W_dec + self.b_dec
#         l2_loss = (x_reconstruct.float() - x.float()).pow(2).sum(-1).mean(0)

#         # l1_loss = self.l1_coeff * (acts.float().abs().sum())
#         l1_loss = self.asl_coeff * self.average_sparsity_loss(acts) + self.psl_coeff * self.partial_sparsity_loss(acts)
#         loss = l2_loss + l1_loss 
#         return loss, x_reconstruct, acts, l2_loss, l1_loss
    
#     def get_dictionary_value(self, id):
#         return self.W_dec.data[id]

#     @torch.no_grad()
#     def remove_parallel_component_of_grads(self):
#         W_dec_normed = self.W_dec / self.W_dec.norm(dim=-1, keepdim=True)
#         W_dec_grad_proj = (self.W_dec.grad * W_dec_normed).sum(-1, keepdim=True) * W_dec_normed
#         self.W_dec.grad -= W_dec_grad_proj


class SparseAutoEncoder(nn.Module):
    def __init__(self, cfg, device='cpu'):
        super().__init__()
        d_hidden = cfg["d_mlp"] * cfg["dict_mult"]
        d_mlp = cfg["d_mlp"]
        l1_coeff = cfg["l1_coeff"]
        dtype = DTYPES[cfg["enc_dtype"]]
        torch.manual_seed(cfg["seed"])
        self.encoder = nn.Linear(d_mlp, d_hidden)
        self.decoder = nn.Linear(d_hidden, d_mlp)
        # self.W_enc = nn.Parameter(torch.nn.init.kaiming_uniform_(torch.empty(d_mlp, d_hidden, dtype=dtype))).to(device).float()
        # self.W_dec = nn.Parameter(torch.nn.init.kaiming_uniform_(torch.empty(d_hidden, d_mlp, dtype=dtype))).to(device).float()
        # self.b_enc = nn.Parameter(torch.zeros(d_hidden, dtype=dtype)).to(device).float()
        # self.b_dec = nn.Parameter(torch.zeros(d_mlp, dtype=dtype)).float()

        # self.W_dec.data[:] = self.W_dec / self.W_dec.norm(dim=-1, keepdim=True)
        self.d_hidden = d_hidden
        self.l1_coeff = l1_coeff
        for param in self.parameters():
            param.requires_grad = True
        # self.to("cuda")
    
    def encode(self, x):
        # return F.relu(x @ self.W_enc + self.b_enc)
        return F.relu(self.encoder(x))
    # we can modify each f here.
    def decode(self, f):
        # return f @ self.W_dec + self.b_dec
        return self.decoder(f)

    # anthropic training forwarding
    def forward(self, x):
        # print(x)
        # # print(self.b_dec)
        # x_cent = x - self.b_dec
        # acts = F.relu(x_cent @ self.W_enc + self.b_enc)
        # x_reconstruct = acts @ self.W_dec + self.b_dec
        noise = 0

        acts = self.encode(x + noise)
        x_reconstruct = self.decode(acts)
        # model = self.dictionary 
        # print("W_enc gradients:")
        # print(self.encoder.weight.grad)
        # print("W_dec gradients:")
        # print(self.decoder.weight.grad)
        # print("b_enc gradients:")
        # print(self.b_enc.grad)
        # print("b_dec gradients:")
        # print(self.b_dec.grad)
        l2_loss = (x_reconstruct.float() - x.float()).pow(2).sum(-1).mean(0)
        l1_loss = self.l1_coeff * (acts.float().abs().sum())
        loss = l2_loss + l1_loss
        return loss, x_reconstruct, acts, l2_loss, l1_loss
    
    def get_dictionary_value(self, id):
        # return self.W_dec.data[id]
        return self.decoder.weight.data.T[id]


# My wrapper of ghost grads implementation
class SparseAutoEncoderGG(Dictionary, nn.Module):
    def __init__(self, cfg, device='cpu'):
        super().__init__()
        d_hidden = cfg["d_mlp"] * cfg["dict_mult"]
        d_mlp = cfg["d_mlp"]
        self.sparsity_coeff = cfg["l1_coeff"]
        dtype = DTYPES[cfg["enc_dtype"]]
        # torch.manual_seed(cfg["seed"])
        self.autoencoder = AutoEncoder(d_mlp, d_hidden).to(device)
        self.l2_loss = nn.MSELoss()
        self.num_samples_since_activated = torch.zeros(cfg["d_mlp"] * cfg["dict_mult"], dtype=int).to(device) # how many samples since each neuron was last activated?
    def encode(self, x):
        return self.autoencoder.encode(x)
    
    def decode(self, f):
        return self.autoencoder.decode(f)

    # our crappy train forwarding loop for pytorch lightning lol
    def forward(self, x, ghost_threshold=1e6):
        # print(x)
        # print(self.b_dec)
        loss = sae_loss(x, self.autoencoder, self.sparsity_coeff, ghost_threshold=ghost_threshold,
                         num_samples_since_activated=self.num_samples_since_activated)
        
        x_reconstruct, f = self.autoencoder(x, output_features=True)

        l2_loss = self.l2_loss(x, x_reconstruct)
        l1_loss = self.sparsity_coeff * f.abs().float().sum()
        return loss, x_reconstruct, f, l2_loss, l1_loss
    
    def get_dictionary_value(self, id):
        return self.autoencoder.decoder.weight.data[:,id] # flipped weights bc linear layer instead of defined matrix



