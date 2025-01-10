import argparse
import sys
from typing import Any, List
from autointerp.debug.generate_rare_diverse import VariationType

def parse_comma_separated_list(arg: str) -> List[str]:
    """Convert comma-separated string to list and validate variation types."""
    if not arg:
        return list(VariationType)  # Return all types if empty
        
    variations = [v.strip().lower() for v in arg.split(',')]
    valid_variations = {v.value for v in VariationType}
    
    # Check for invalid types
    invalid_variations = set(variations) - valid_variations
    if invalid_variations:
        raise argparse.ArgumentTypeError(
            f"Invalid variation types: {invalid_variations}.\n"
            f"Valid types are: {', '.join(valid_variations)}"
        )
    
    return variations

def parse_args() -> Any:
    parser = argparse.ArgumentParser(description='Common Arguments for Experiments')

    parser.add_argument(
        '-variations',
        type=parse_comma_separated_list,
        default=None,
        help=(
            'Comma-separated list of variation types to use. '
            'Valid options: synonym, abbreviation, misspelling, annotation. '
            'Example: -variations synonym,abbreviation,misspelling'
        )
    )
    # Existing arguments
    parser.add_argument('-loss', '--loss_function_type',
                       type=str,
                       choices=['recall', 'binary_recall', 'cosine'],
                       default='binary_recall',
                       help='Type of loss function to use')
    
    parser.add_argument('-gpu', '--gpu_id',
                       type=int,
                       default=3,
                       help='GPU ID to use for training')
    
    parser.add_argument('--condor',
                       action='store_true',
                       help='Whether running on Condor cluster')
    
    parser.add_argument('-llm',
                       type=str,
                       choices=['medllama3_70b', 'medllama3_8b', 'llama3_70b', 'llama3_8b'],
                       default="medllama3_70b",
                       help='Which LLM to use')
    
    parser.add_argument('-type',
                       type=str,
                       choices=['gold_label', 'gen_rare_diverse', 'debug_emnlp', 'debug_dila', 
                               'generate', 'generate_contextualized', 'gen_simple', 'gen_rare', 
                               'gen_rare_diverse', 'gen_rare_diverse_mc'],
                       default="gen_rare_diverse",
                       help='Experiment type')
    
    # Additional arguments from your original code
    parser.add_argument('-debug',
                       action='store_true',
                       default=False,
                       help='Enable debug mode')
    
    parser.add_argument('-question_type',
                       type=str,
                       default="basic",
                       help='Type of questions to generate')
    
    parser.add_argument('-icl',
                       action='store_true',
                       help='Enable in-context learning')
    
    parser.add_argument('-context_type',
                       type=str,
                       default="basic",
                       help='Type of context to use')
    
    parser.add_argument('-l1',
                       type=float,
                       default=0.0001,
                       help='L1 coefficient value')
    
    parser.add_argument('-topk',
                       type=int,
                       default=4,
                       help='Top K value for operations')
    
    parser.add_argument('-seed',
                       type=int,
                       default=1337,
                       help='Random seed for reproducibility')
    
    parser.add_argument('-n_batches',
                       type=int,
                       default=None,
                       help='Number of batches to process')
    
    parser.add_argument('-run_id',
                       type=int,
                    #    required=True,
                       help='Unique identifier for the run')
    
    parser.add_argument('-alpha',
                       type=int,
                       default=8,
                       help='Alpha parameter value')
    
    parser.add_argument('-ddp',
                       action='store_true',
                       help='Enable distributed data parallel')
    
    parser.add_argument('-scheduler',
                       action='store_true',
                       help='Enable learning rate scheduler')
    
    parser.add_argument('-freeze_dict',
                       action='store_true',
                       help='Freeze dictionary weights')
    
    parser.add_argument('-optuna',
                       action='store_true',
                       help='Enable Optuna hyperparameter optimization')
    
    parser.add_argument('-epochs',
                       type=int,
                       default=20,
                       help='Number of training epochs')
    
    parser.add_argument('-dict_epochs',
                       type=int,
                       default=5,
                       help='Number of dictionary training epochs')
    
    parser.add_argument('-test',
                       action='store_true',
                       help='Run in test mode')
    
    parser.add_argument('-freeze_plm_icd',
                       action='store_true',
                       help='Freeze PLM ICD weights')
    
    parser.add_argument('-classifier',
                       type=str,
                       default="simple",
                       help='Type of classifier to use')
    
    parser.add_argument('-ft_batchsize',
                       type=int,
                       default=8,
                       help='Batch size for fine-tuning')
    
    parser.add_argument('-use_ft_wts',
                       action='store_true',
                       help='Use fine-tuned weights')
    
    parser.add_argument('-experiment',
                       type=str,
                    #    required=True,
                       help='Experiment name')
    
    parser.add_argument('-dataset',
                       type=str,
                       default=None,
                       help='Dataset to use')
    
    parser.add_argument('-pretrained_dict',
                       action='store_true',
                       help='Use pretrained dictionary')
    
    parser.add_argument('-guided',
                       action='store_true',
                       help='Use reconstruction loss')
    
    parser.add_argument('-search',
                       action='store_true',
                       help='Enable hyperparameter search')
    
    parser.add_argument('-load',
                       type=str,
                       default=None,
                       help='Path to checkpoint to load')
    
    parser.add_argument('-lr',
                       type=float,
                       default=0.0001,
                       help='Learning rate')
    
    parser.add_argument('-baseline',
                       type=str,
                       default='PCA',
                       help='Baseline method to use')
    
    parser.add_argument('-text_type',
                       type=str,
                       default="non_contextualized",
                       help='Type of synthetic text to generate')
    
    parser.add_argument('-n_notes_per_f',
                       type=int,
                       default=10,
                       help='Number of notes per feature')

    parser.add_argument('-pretrain',
                       type=str,
                       default=None,
                       help='Pretrain step procedure')
    
    args = parser.parse_args()
    if args.variations is None:
        args.variations = [v.value for v in VariationType]
    return args

# Helper function to maintain backward compatibility
def get_args_dict(args: Any) -> dict:
    """Convert argparse namespace to dictionary with original getter function names."""
    return {
        'debug': args.debug,
        'llm': args.llm,
        'question_type': args.question_type,
        'icl': args.icl,
        'context_type': args.context_type,
        'l1_coeff': args.l1,
        'topk': args.topk,
        'seed': args.seed,
        'n_batches': args.n_batches,
        'run_id': args.run_id,
        'alpha': args.alpha,
        'ddp': args.ddp,
        'scheduler': args.scheduler,
        'freeze_dictionary': args.freeze_dict,
        'optuna': args.optuna,
        'epochs': args.epochs,
        'dict_epochs': args.dict_epochs,
        'test': args.test,
        'freeze_plm_icd': args.freeze_plm_icd,
        'classifier': args.classifier,
        'finetune_batchsize': args.ft_batchsize,
        'use_finetuned_weights': args.use_ft_wts,
        'experiment': args.experiment,
        'dataset': args.dataset,
        'use_pretrained_dict': args.pretrained_dict,
        'gpu': args.gpu_id,
        'type': args.type,
        'tune': args.search,
        'use_reconstruction_loss': args.guided,
        'load_chkpt': args.load,
        'l1_coefficient': args.l1,
        'lr': args.lr,
        'baseline': args.baseline,
        'pretrain_step_procedure': args.pretrain
    }


# Example usage helper function
def get_enabled_variations(args: Any) -> List[str]:
    """Get list of enabled variation types from args."""
    return args.variations

# Example usage
if __name__ == "__main__":
    args = parse_args()
    # For backward compatibility with existing code
    args_dict = get_args_dict(args)
    
    # You can now use either args directly or args_dict
    print(f"GPU ID: {args.gpu_id}")  # New style
    print(f"GPU ID: {args_dict['gpu']}")  # Old style