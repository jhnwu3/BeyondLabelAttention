from interpret.utils import get_chkpt_path, get_classes
from interpret.ablation import * 
from interpret.ablation_baseline import * 
from interpret.build_dict import * 
from interpret.build_dict_baseline import *
from interpret.similarity import *
from interpret.similarity_baseline import *
from interpret.stopword import *
from interpret.stopword_baseline import *


def ablation_baseline_experiment(test_loader, lit_model, baseline, baseline_model, device, num_batches, output_data_folder, nRuns=1):
    full_ablation_path = os.path.join(output_data_folder, f"{baseline}_full_top1_ablation_drops{num_batches}.json")
    f_metrics = compare_all_feats_all_tokens_only_baseline(test_loader, lit_model, baseline_model, device, n_batches=num_batches, quantile= 0.95, path=full_ablation_path)
    for key in f_metrics.keys():
        print(f"{key}:", f_metrics[key])

    all_metrics = {"p_delta_ablate_all": [], 
                   "p_delta_ablate_half": [], 
                   "p_delta_ablate_half_then_f_ablate": [], 
                   "p_delta_ablate_all_f_ablate": [], 
                   "p_delta_laat_not_targets_ablate_all": [], 
                   "p_delta_laat_not_targets_ablate_half": [],
                    "p_delta_laat_not_targets_ablate_half_then_f_ablate": [], 
                    "p_delta_laat_not_targets_ablate_all_f_ablate": [],
                    "p_delta_suff_laat": [],
                    "p_delta_laat_not_targets_suff_laat": [],
                    "p_delta_suff_f": [],
                    "p_delta_laat_not_targets_suff_f": []}
        
    for i in range(nRuns):
        comp_ablation_path = os.path.join(output_data_folder, f"{baseline}_ablation_comprehensive{num_batches}_run{i}.json")
        metrics = get_various_ablation_drops_baseline(test_loader, lit_model, baseline_model, device, n_batches=num_batches, quantile= 0.95, path=comp_ablation_path)
        print(metrics)
        
        for key in metrics.keys():
            all_metrics[key].append(metrics[key])
    
    for key in all_metrics.keys():
        all_metrics[key] = np.array(all_metrics[key])
        print(f"Running Average {key}:", all_metrics[key].mean())
        print(f"Running STD {key}:", all_metrics[key].std())
    return all_metrics, f_metrics

def ablation_baseline_experiment_revised(test_loader, lit_model, baseline, baseline_model, device, num_batches, output_data_folder, nRuns=5):
    full_ablation_path = os.path.join(output_data_folder, f"{baseline}_full_top1_ablation_drops{num_batches}.json")
    f_metrics = {}
    # f_metrics = compare_all_feats_all_tokens_only_baseline_revised(test_loader, lit_model, baseline_model, device, n_batches=num_batches, quantile= 0.95, path=full_ablation_path)
    # for key in f_metrics.keys():
        # print(f"{key}:", f_metrics[key])

    all_metrics = {"p_delta_ablate_all": [], 
                   "p_delta_ablate_half": [], 
                   "p_delta_ablate_half_then_f_ablate": [], 
                   "p_delta_ablate_all_f_ablate": [], 
                   "p_delta_laat_not_targets_ablate_all": [], 
                   "p_delta_laat_not_targets_ablate_half": [],
                    "p_delta_laat_not_targets_ablate_half_then_f_ablate": [], 
                    "p_delta_laat_not_targets_ablate_all_f_ablate": []}
        
    for i in range(nRuns):
        comp_ablation_path = os.path.join(output_data_folder, f"{baseline}_ablation_comprehensive{num_batches}_run{i}.json")
        metrics = get_various_ablation_drops_baseline_revised(test_loader, lit_model, baseline_model, device, n_batches=num_batches, quantile= 0.95, path=comp_ablation_path)
        print(metrics)
        
        for key in metrics.keys():
            all_metrics[key].append(metrics[key])
    
    for key in all_metrics.keys():
        all_metrics[key] = np.array(all_metrics[key])
        print(f"Running Average {key}:", all_metrics[key].mean())
        print(f"Running STD {key}:", all_metrics[key].std())
    return all_metrics, f_metrics


def ablation_experiment(test_loader, lit_model, baseline, device, num_batches, output_data_folder, nRuns=5):
    full_ablation_path = os.path.join(output_data_folder, f"{baseline}_full_top1_ablation_drops{num_batches}.json")
    f_metrics = compare_all_feats_all_tokens_only(test_loader, lit_model, device, n_batches=num_batches, quantile= 0.95, path=full_ablation_path)
    for key in f_metrics.keys():
        print(f"{key}:", f_metrics[key])

    all_metrics = {"p_delta_ablate_all": [], 
                   "p_delta_ablate_half": [], 
                   "p_delta_ablate_half_then_f_ablate": [], 
                   "p_delta_ablate_all_f_ablate": [], 
                   "p_delta_laat_not_targets_ablate_all": [], 
                   "p_delta_laat_not_targets_ablate_half": [],
                    "p_delta_laat_not_targets_ablate_half_then_f_ablate": [], 
                    "p_delta_laat_not_targets_ablate_all_f_ablate": []}
        
    for i in range(nRuns):
        comp_ablation_path = os.path.join(output_data_folder, f"{baseline}_ablation_comprehensive{num_batches}_run{i}.json")
        metrics = get_various_ablation_drops(test_loader, lit_model, device, n_batches=num_batches, quantile= 0.95, path=comp_ablation_path)
        print(metrics)
        
        for key in metrics.keys():
            all_metrics[key].append(metrics[key])
    
    for key in all_metrics.keys():
        all_metrics[key] = np.array(all_metrics[key])
        print(f"Running Average {key}:", all_metrics[key].mean())
        print(f"Running STD {key}:", all_metrics[key].std())
    return all_metrics, f_metrics

def ablation_experiment_revised(test_loader, lit_model, baseline, device, num_batches, output_data_folder, nRuns=5):
    full_ablation_path = os.path.join(output_data_folder, f"{baseline}_full_top1_ablation_drops{num_batches}.json")
    f_metrics = compare_all_feats_all_tokens_only_revised(test_loader, lit_model, device, n_batches=num_batches, quantile= 0.95, path=full_ablation_path)
    for key in f_metrics.keys():
        print(f"{key}:", f_metrics[key])

    all_metrics = {"p_delta_ablate_all": [], 
                   "p_delta_ablate_half": [], 
                   "p_delta_ablate_half_then_f_ablate": [], 
                   "p_delta_ablate_all_f_ablate": [], 
                   "p_delta_laat_not_targets_ablate_all": [], 
                   "p_delta_laat_not_targets_ablate_half": [],
                    "p_delta_laat_not_targets_ablate_half_then_f_ablate": [], 
                    "p_delta_laat_not_targets_ablate_all_f_ablate": [],
                    "p_delta_suff_laat": [],
                    "p_delta_laat_not_targets_suff_laat":[],
                    "p_delta_suff_f": [],
                    "p_delta_laat_not_targets_suff_f": [],
                    "total_notes": []}
        
    for i in range(nRuns):
        comp_ablation_path = os.path.join(output_data_folder, f"{baseline}_ablation_comprehensive{num_batches}_run{i}.json")
        metrics = get_various_ablation_drops_revised(test_loader, lit_model, device, n_batches=num_batches, quantile= 0.95, path=comp_ablation_path)
        print(metrics)
        
        for key in metrics.keys():
            all_metrics[key].append(metrics[key])
    
    for key in all_metrics.keys():
        all_metrics[key] = np.array(all_metrics[key])
        print(f"Running Average {key}:", all_metrics[key].mean())
        print(f"Running STD {key}:", all_metrics[key].std())
    return all_metrics, f_metrics


def similarity_experiment(test_loader, sentence_transformer, lit_model, num_batches, output_data_folder, baseline, text_transform, device):
    kTokens = [2,4, 10]
    top=500
    random_cos = []
    for k in kTokens:
        cos = get_feature_cosine_similarity_memory_safe(sentence_transformer, 
                                                                        lit_model, 
                                                                        test_loader, 
                                                                        text_transform, 
                                                                        device, 
                                                                        num_batches = num_batches, 
                                                                        k=k, 
                                                                        threshold = 0.0, 
                                                                        top=top)
        random_cos.append(cos.item())
        print(f"K: {k}, Cosine Similarity: {cos}")
    # save the cosine similarities to a file
    df = {"K": kTokens, "Cosine Similarity": random_cos}
    df = pd.DataFrame(df)
    cos_path = os.path.join(output_data_folder, f"{baseline}_cosine_similarity{num_batches}.csv")
    df.to_csv(cos_path)
    return df

def similarity_baseline_experiment(test_loader, sentence_transformer, lit_model, num_batches, output_data_folder, baseline, baseline_model, text_transform, device):
    kTokens = [2,4, 10]
    top=500
    random_cos = []
    for k in kTokens:
        cos = get_feature_cosine_similarity_memory_safe_best_case_baseline(sentence_transformer, 
                                                                        lit_model, 
                                                                        baseline_model, 
                                                                        test_loader, 
                                                                        text_transform, 
                                                                        device, 
                                                                        num_batches = num_batches, 
                                                                        k=k, 
                                                                        threshold = 0.0, 
                                                                        top=top)
        
        random_cos.append(cos.item())
        print(f"K: {k}, Cosine Similarity: {cos}")
    # save the cosine similarities to a file
    df = {"K": kTokens, "Cosine Similarity": random_cos}
    df = pd.DataFrame(df)
    cos_path = os.path.join(output_data_folder, f"{baseline}_cosine_similarity{num_batches}.csv")
    df.to_csv(cos_path)
    return df

# implement later! We need the dictionaries to be able to do these!
def stopword_experiment(num_batches, save_path):
    return None

def stopword_baseline_experiment(num_batches, save_path):
    return None