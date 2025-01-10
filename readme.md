# Beyond Label Attention: Transparency in Language Models for Automated Medical Coding via Dictionary Learning

[Paper](https://arxiv.org/abs/2411.00173)

## Prerequisites

All requirements to run this project, including the dataset, can be found [here](https://github.com/JoakimEdin/medical-coding-reproducibility) in Joakim's reproducibility study. Please follow their step by step guide entirely to get all requirements, PLM-ICD, and also the MIMIC-III clean dataset. This was a project jerry-rigged on top of that repository.

Please note: **Using LLMs requires a much more recent version of HuggingFace transformers, meaning you'll need to have 2 environments. 1 for training the sparse autoencoder, and the other for running a large language model for interpretability metrics I was previously working on a MIMIC-III medical coding dataloader [here](https://github.com/jhnwu3/MIMIC_ICD_Coding) , but this code doesn't support this in its training pipeline. **

Personal note: Honestly, it's definitely a pain to reproduce this work, but if you already have an ICD coding pipeline setup, simply look towards the training files, and if you can, simply supplant the loaded dataset we're using with your own. There's challenges in reproducing the original reproducibility work, mostly because we use PyTorch lightning and there's things underneath the hood that are different than the existing reproducibility study for PLM-ICD (meaning our training setup might be suboptimal).

## Training

To train the sparse autoencoders on embeddings, please see train_saenc.py

    python3 train_saenc.py

It should output some arguments in case you want to run it yourself.


## Sampling Dictionary Contexts and Getting Comprehensiveness Metrics

Please run:

python3 emnlp_generate_dictionary_contexts.py

python3 emnlp_generate_ablated_cls_maps.py


## Metrics

To get feature identification accuracies: 

python3 generate_feature_summaries.py

To get semantic similarity measures:

python3 emnlp_similarity.py

To get steering experiments:

python3 emnlp_steering_experiment.py

The code used to generate human evaluations:

python3 emnlp_generate_human_eval.py

We also run other experiments like the hidden meaning experiments in the jupyter notebook

emnlp_hidden_meaning.ipynb and emnlp_human_eval.ipynb as well as some of the feature clamping experiments in emnlp_clamp.ipynb and emnlp_graph.ipynb. The other notebooks are messy, but they were used back when I was prototyping the experiments. 


## Apology for not making the pipeline fully reproducible,

I'm leaving the code here for now, for those who just want to use or see the PyTorch module and training in their own pipeline. But, if people are interested, please email me at johnwu3@illinois.edu and I will get around to streamlining the training (especially dataloading) process such that it can be reproduced end-to-end as long as someone has access to MIMIC. I'll admit I should've been more organized here.
