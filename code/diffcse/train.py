import logging
import math
import os
import sys
from dataclasses import dataclass, field
from typing import Optional, Union, List, Dict, Tuple
import torch
import collections
import random

from datasets import load_dataset

import transformers
from transformers import (
    CONFIG_MAPPING,
    MODEL_FOR_MASKED_LM_MAPPING,
    AutoConfig,
    AutoModelForMaskedLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    DataCollatorWithPadding,
    HfArgumentParser,
    Trainer,
    TrainingArguments,
    default_data_collator,
    set_seed,
    EvalPrediction,
    BertModel,
    BertForPreTraining,
    RobertaModel,
    RobertaForMaskedLM
)
from transformers.tokenization_utils_base import BatchEncoding, PaddingStrategy, PreTrainedTokenizerBase
from transformers.trainer_utils import is_main_process
from transformers.data.data_collator import DataCollatorForLanguageModeling
from transformers.file_utils import cached_property, torch_required, is_torch_available, is_torch_tpu_available
from diffcse.models import RobertaForCL, BertForCL, EDIT_REPLACE, EDIT_INSERT, EDIT_DELETE
from diffcse.trainers import CLTrainer

logger = logging.getLogger(__name__)
MODEL_CONFIG_CLASSES = list(MODEL_FOR_MASKED_LM_MAPPING.keys())
MODEL_TYPES = tuple(conf.model_type for conf in MODEL_CONFIG_CLASSES)

@dataclass
class ModelArguments:
    """
    Arguments pertaining to which model/config/tokenizer we are going to fine-tune, or train from scratch.
    """

    # Huggingface's original arguments
    model_name_or_path: Optional[str] = field(
        default=None,
        metadata={
            "help": "The model checkpoint for weights initialization."
            "Don't set if you want to train a model from scratch."
        },
    )
    generator_name: Optional[str] = field(
        default=None,
        metadata={
            "help": "The model checkpoint for weights of the generator model."
        },
    )
    model_type: Optional[str] = field(
        default=None,
        metadata={"help": "If training from scratch, pass a model type from the list: " + ", ".join(MODEL_TYPES)},
    )
    config_name: Optional[str] = field(
        default=None, metadata={"help": "Pretrained config name or path if not the same as model_name"}
    )
    tokenizer_name: Optional[str] = field(
        default=None, metadata={"help": "Pretrained tokenizer name or path if not the same as model_name"}
    )
    cache_dir: Optional[str] = field(
        default=None,
        metadata={"help": "Where do you want to store the pretrained models downloaded from huggingface.co"},
    )
    use_fast_tokenizer: bool = field(
        default=True,
        metadata={"help": "Whether to use one of the fast tokenizer (backed by the tokenizers library) or not."},
    )
    model_revision: str = field(
        default="main",
        metadata={"help": "The specific model version to use (can be a branch name, tag name or commit id)."},
    )
    use_auth_token: bool = field(
        default=False,
        metadata={
            "help": "Will use the token generated when running `transformers-cli login` (necessary to use this script "
            "with private models)."
        },
    )
    temp: float = field(
        default=0.05,
        metadata={
            "help": "Temperature for softmax."
        }
    )
    pooler_type: str = field(
        default="cls",
        metadata={
            "help": "What kind of pooler to use (cls, cls_before_pooler, avg, avg_top2, avg_first_last)."
        }
    ) 
    hard_negative_weight: float = field(
        default=0,
        metadata={
            "help": "The **logit** of weight for hard negatives (only effective if hard negatives are used)."
        }
    )
    batchnorm: bool = field(
        default=False,
        metadata={
            "help": "Whether to use two-layer mlp for the pooler."
        }
    )
    lambda_weight: float = field(
        default=0.1,
        metadata={
            "help": "Weight for lambda."
        }
    )
    mlp_only_train: bool = field(
        default=False,
        metadata={
            "help": "Use MLP only during training"
        }
    )
    before_mlp: bool = field(
        default=False,
        metadata={
            "help": "Use the embedding before MLP for the conditional electra task"
        }
    )
    masking_ratio: float = field(
        default=0.15, 
        metadata={"help": "Ratio of tokens to mask for MLM"}
    )
    skip_rtd: bool = field(
        default=False,
        metadata={"help": "With lambda_weight 0, do not build or run the generator and discriminator (plain SimCSE)"}
    )
    # Ablation patches of the paper's Tables 3 and 4 (our reconstruction, not in the released code; default off).
    # Design notes: code/diffcse/PATCHES.md
    no_contrastive: bool = field(
        default=False,
        metadata={"help": "Table 3 'w/o contrastive loss': drop the contrastive term, loss = lambda_weight * "
                  "conditional (RTD/aux) loss"}
    )
    aux_objective: str = field(
        default="rtd",
        metadata={"help": "Objective of the conditional discriminator: rtd (released DiffCSE), cmlm (conditional "
                  "MLM on the masked same sentence), clm (conditional corrective LM, no copy mechanism)"}
    )
    edit_type: str = field(
        default="replace",
        metadata={"help": "Edit that builds the RTD input: replace (released DiffCSE, MLM replacement), insert, "
                  "delete, all (each sentence draws one of the three uniformly). The edit ratio is "
                  "--masking_ratio."}
    )


@dataclass
class DataTrainingArguments:
    """
    Arguments pertaining to what data we are going to input our model for training and eval.
    """

    # Huggingface's original arguments. 
    dataset_name: Optional[str] = field(
        default=None, metadata={"help": "The name of the dataset to use (via the datasets library)."}
    )
    dataset_config_name: Optional[str] = field(
        default=None, metadata={"help": "The configuration name of the dataset to use (via the datasets library)."}
    )
    overwrite_cache: bool = field(
        default=False, metadata={"help": "Overwrite the cached training and evaluation sets"}
    )
    validation_split_percentage: Optional[int] = field(
        default=5,
        metadata={
            "help": "The percentage of the train set used as validation set in case there's no validation split"
        },
    )
    preprocessing_num_workers: Optional[int] = field(
        default=None,
        metadata={"help": "The number of processes to use for the preprocessing."},
    )

    # SimCSE's arguments
    train_file: Optional[str] = field(
        default=None, 
        metadata={"help": "The training data file (.txt or .csv)."}
    )
    max_seq_length: Optional[int] = field(
        default=32,
        metadata={
            "help": "The maximum total input sequence length after tokenization. Sequences longer "
            "than this will be truncated."
        },
    )
    pad_to_max_length: bool = field(
        default=False,
        metadata={
            "help": "Whether to pad all samples to `max_seq_length`. "
            "If False, will pad the samples dynamically when batching to the maximum length in the batch."
        },
    )

    def __post_init__(self):
        if self.dataset_name is None and self.train_file is None and self.validation_file is None:
            raise ValueError("Need either a dataset name or a training/validation file.")
        else:
            if self.train_file is not None:
                extension = self.train_file.split(".")[-1]
                assert extension in ["csv", "json", "txt"], "`train_file` should be a csv, a json or a txt file."


@dataclass
class OurTrainingArguments(TrainingArguments):
    # Evaluation
    ## By default, we evaluate STS (dev) during training (for selecting best checkpoints) and evaluate 
    ## both STS and transfer tasks (dev) at the end of training. Using --eval_transfer will allow evaluating
    ## both STS and transfer tasks (dev) during training.
    eval_transfer: bool = field(
        default=False,
        metadata={"help": "Evaluate transfer task dev sets (in validation)."}
    )
    # Optional SentEval data copy for the dev evaluation (e.g. with a Vietnamese STS-B dev). None = the repo's ./SentEval/data.
    senteval_data_dir: Optional[str] = field(
        default=None,
        metadata={"help": "SentEval task_path (folder that contains downstream/) for the dev evaluation. "
                  "Default: ./SentEval/data (unchanged behaviour)."}
    )
    # Crash-resume (off by default)
    resume_dir: Optional[str] = field(
        default=None,
        metadata={"help": "Directory holding the latest full training state (model incl. discriminator, RTD head and "
                  "generator, optimizer, scheduler, AMP scaler, RNG, trainer state, best-checkpoint snapshot). "
                  "If it holds a state, training resumes from it. Requires --resume_save_steps."}
    )
    resume_save_steps: int = field(
        default=0,
        metadata={"help": "Write a full training state to --resume_dir every N optimizer steps (0 = off)."}
    )
    resume_lock_timeout_min: float = field(
        default=180,
        metadata={"help": "A --resume_dir lock held by a process on ANOTHER host counts as live while its heartbeat "
                  "(written at load and at each state save) is younger than this. On the same host the holder's PID decides."}
    )
    resume_max_save_failures: int = field(
        default=3,
        metadata={"help": "A failed state save is logged and training continues (the last good state is kept); the run "
                  "stops after this many consecutive failed saves. A lost --resume_dir lock always stops it."}
    )

    @cached_property
    @torch_required
    def _setup_devices(self) -> "torch.device":
        logger.info("PyTorch: setting up devices")
        if self.no_cuda:
            device = torch.device("cpu")
            self._n_gpu = 0
        elif is_torch_tpu_available():
            device = xm.xla_device()
            self._n_gpu = 0
        elif self.local_rank == -1:
            # if n_gpu is > 1 we'll use nn.DataParallel.
            # If you only want to use a specific subset of GPUs use `CUDA_VISIBLE_DEVICES=0`
            # Explicitly set CUDA to the first (index 0) CUDA device, otherwise `set_device` will
            # trigger an error that a device index is missing. Index 0 takes into account the
            # GPUs available in the environment, so `CUDA_VISIBLE_DEVICES=1,2` with `cuda:0`
            # will use the first GPU in that env, i.e. GPU#1
            device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
            # Sometimes the line in the postinit has not been run before we end up here, so just checking we're not at
            # the default value.
            self._n_gpu = torch.cuda.device_count()
        else:
            # Here, we'll use torch.distributed.
            # Initializes the distributed backend which will take care of synchronizing nodes/GPUs
            #
            # deepspeed performs its own DDP internally, and requires the program to be started with:
            # deepspeed  ./program.py
            # rather than:
            # python -m torch.distributed.launch --nproc_per_node=2 ./program.py
            if self.deepspeed:
                from .integrations import is_deepspeed_available

                if not is_deepspeed_available():
                    raise ImportError("--deepspeed requires deepspeed: `pip install deepspeed`.")
                import deepspeed

                deepspeed.init_distributed()
            else:
                torch.distributed.init_process_group(backend="nccl")
            device = torch.device("cuda", self.local_rank)
            self._n_gpu = 1

        if device.type == "cuda":
            torch.cuda.set_device(device)

        return device


def main():
    # See all possible arguments in src/transformers/training_args.py
    # or by passing the --help flag to this script.
    # We now keep distinct sets of args, for a cleaner separation of concerns.

    parser = HfArgumentParser((ModelArguments, DataTrainingArguments, OurTrainingArguments))
    if len(sys.argv) == 2 and sys.argv[1].endswith(".json"):
        # If we pass only one argument to the script and it's the path to a json file,
        # let's parse it to get our arguments.
        model_args, data_args, training_args = parser.parse_json_file(json_file=os.path.abspath(sys.argv[1]))
    else:
        model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    if (training_args.resume_dir is None) != (training_args.resume_save_steps <= 0):
        raise ValueError("--resume_dir and --resume_save_steps (> 0) must be given together")
    if training_args.resume_max_save_failures < 1:
        raise ValueError(f"--resume_max_save_failures must be >= 1, got {training_args.resume_max_save_failures}")
    if model_args.aux_objective not in ("rtd", "cmlm", "clm"):
        raise ValueError(f"--aux_objective must be rtd, cmlm or clm, got {model_args.aux_objective!r}")
    if model_args.edit_type not in ("replace", "insert", "delete", "all"):
        raise ValueError(f"--edit_type must be replace, insert, delete or all, got {model_args.edit_type!r}")
    ablation_patch = model_args.no_contrastive or model_args.aux_objective != "rtd" or model_args.edit_type != "replace"
    if ablation_patch and model_args.skip_rtd:
        raise ValueError("--skip_rtd removes the generator and discriminator; it cannot be combined with "
                         "--no_contrastive, --aux_objective or --edit_type")
    if model_args.no_contrastive and model_args.lambda_weight <= 0:
        raise ValueError("--no_contrastive needs --lambda_weight > 0 (the loss is lambda_weight * RTD loss)")
    if model_args.edit_type != "replace" and model_args.aux_objective != "rtd":
        raise ValueError("--edit_type insert/delete/all builds RTD labels; it requires --aux_objective rtd")
    if model_args.edit_type != "replace" and data_args.pad_to_max_length:
        raise ValueError("--edit_type insert/delete/all is implemented in OurDataCollatorWithPadding, which "
                         "--pad_to_max_length does not use")

    if (
        os.path.exists(training_args.output_dir)
        and os.listdir(training_args.output_dir)
        and training_args.do_train
        and not training_args.overwrite_output_dir
    ):
        raise ValueError(
            f"Output directory ({training_args.output_dir}) already exists and is not empty."
            "Use --overwrite_output_dir to overcome."
        )

    # Setup logging
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s -   %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO if is_main_process(training_args.local_rank) else logging.WARN,
    )

    # Log on each process the small summary:
    logger.warning(
        f"Process rank: {training_args.local_rank}, device: {training_args.device}, n_gpu: {training_args.n_gpu}"
        + f" distributed training: {bool(training_args.local_rank != -1)}, 16-bits training: {training_args.fp16}"
    )
    # Set the verbosity to info of the Transformers logger (on main process only):
    if is_main_process(training_args.local_rank):
        transformers.utils.logging.set_verbosity_info()
        transformers.utils.logging.enable_default_handler()
        transformers.utils.logging.enable_explicit_format()
    logger.info("Training/evaluation parameters %s", training_args)
    if ablation_patch:
        logger.warning(f"Ablation patch active (our reconstruction, not the released DiffCSE): "
                       f"no_contrastive={model_args.no_contrastive}, aux_objective={model_args.aux_objective}, "
                       f"edit_type={model_args.edit_type}, lambda_weight={model_args.lambda_weight}, "
                       f"masking_ratio={model_args.masking_ratio}")

    # Set seed before initializing model.
    set_seed(training_args.seed)

    # Get the datasets: you can either provide your own CSV/JSON/TXT training and evaluation files (see below)
    # or just provide the name of one of the public datasets available on the hub at https://huggingface.co/datasets/
    # (the dataset will be downloaded automatically from the datasets Hub
    #
    # For CSV/JSON files, this script will use the column called 'text' or the first column. You can easily tweak this
    # behavior (see below)
    #
    # In distributed training, the load_dataset function guarantee that only one local process can concurrently
    # download the dataset.
    data_files = {}
    if data_args.train_file is not None:
        data_files["train"] = data_args.train_file
    extension = data_args.train_file.split(".")[-1]
    if extension == "txt":
        extension = "text"
    if extension == "csv":
        datasets = load_dataset(extension, data_files=data_files, cache_dir="./data/", delimiter="\t" if "tsv" in data_args.train_file else ",")
    else:
        datasets = load_dataset(extension, data_files=data_files, cache_dir="./data/")

    # See more about loading any type of standard or custom dataset (from files, python dict, pandas DataFrame, etc) at
    # https://huggingface.co/docs/datasets/loading_datasets.html.

    # Load pretrained model and tokenizer
    #
    # Distributed training:
    # The .from_pretrained methods guarantee that only one local process can concurrently
    # download model & vocab.
    config_kwargs = {
        "cache_dir": model_args.cache_dir,
        "revision": model_args.model_revision,
        "use_auth_token": True if model_args.use_auth_token else None,
    }
    if model_args.config_name:
        config = AutoConfig.from_pretrained(model_args.config_name, **config_kwargs)
    elif model_args.model_name_or_path:
        config = AutoConfig.from_pretrained(model_args.model_name_or_path, **config_kwargs)
    else:
        config = CONFIG_MAPPING[model_args.model_type]()
        logger.warning("You are instantiating a new config instance from scratch.")

    tokenizer_kwargs = {
        "cache_dir": model_args.cache_dir,
        "use_fast": model_args.use_fast_tokenizer,
        "revision": model_args.model_revision,
        "use_auth_token": True if model_args.use_auth_token else None,
    }
    if model_args.tokenizer_name:
        tokenizer = AutoTokenizer.from_pretrained(model_args.tokenizer_name, **tokenizer_kwargs)
    elif model_args.model_name_or_path:
        tokenizer = AutoTokenizer.from_pretrained(model_args.model_name_or_path, **tokenizer_kwargs)
    else:
        raise ValueError(
            "You are instantiating a new tokenizer from scratch. This is not supported by this script."
            "You can do it from another script, save it, and load it from here, using --tokenizer_name."
        )

    if model_args.model_name_or_path:
        if 'roberta' in model_args.model_name_or_path:
            model = RobertaForCL.from_pretrained(
                model_args.model_name_or_path,
                from_tf=bool(".ckpt" in model_args.model_name_or_path),
                config=config,
                cache_dir=model_args.cache_dir,
                revision=model_args.model_revision,
                use_auth_token=True if model_args.use_auth_token else None,
                model_args=model_args                  
            )
            pretrained_model = RobertaForMaskedLM.from_pretrained(model_args.model_name_or_path)
            if model_args.aux_objective != "rtd":
                # cmlm/clm: vocabulary head of the conditional objective starts from the pretrained MLM head
                model.lm_head.load_state_dict(pretrained_model.lm_head.state_dict())
                logger.info("Loaded the pretrained MLM head into lm_head for --aux_objective %s", model_args.aux_objective)
            model.electra_head = torch.nn.Linear(768, 2)
            model.discriminator.load_state_dict(pretrained_model.roberta.state_dict(), strict=False)
        elif 'bert' in model_args.model_name_or_path:
            model = BertForCL.from_pretrained(
                model_args.model_name_or_path,
                from_tf=bool(".ckpt" in model_args.model_name_or_path),
                config=config,
                cache_dir=model_args.cache_dir,
                revision=model_args.model_revision,
                use_auth_token=True if model_args.use_auth_token else None,
                model_args=model_args
            )
            pretrained_model = BertForPreTraining.from_pretrained(model_args.model_name_or_path)
            if model_args.aux_objective != "rtd":
                # cmlm/clm: vocabulary head of the conditional objective starts from the pretrained MLM head
                model.lm_head.load_state_dict(pretrained_model.cls.predictions.state_dict())
                logger.info("Loaded the pretrained MLM head into lm_head for --aux_objective %s", model_args.aux_objective)
            model.electra_head = torch.nn.Linear(768, 2)
            model.discriminator.load_state_dict(pretrained_model.bert.state_dict(), strict=False)
        else:
            raise NotImplementedError
    else:
        raise NotImplementedError
        logger.info("Training new model from scratch")
        model = AutoModelForMaskedLM.from_config(config)

    model.resize_token_embeddings(len(tokenizer))
    if model_args.skip_rtd:
        if model_args.lambda_weight != 0:
            raise ValueError("--skip_rtd requires --lambda_weight 0")
        # Removed before the Trainer moves the model to GPU, so time and VRAM are those of SimCSE
        del model.generator, model.discriminator, model.electra_head, model.lm_head

    # Prepare features
    column_names = datasets["train"].column_names
    sent2_cname = None
    if len(column_names) == 2:
        # Pair datasets
        sent0_cname = column_names[0]
        sent1_cname = column_names[1]
    elif len(column_names) == 3:
        # Pair datasets with hard negatives
        sent0_cname = column_names[0]
        sent1_cname = column_names[1]
        sent2_cname = column_names[2]
    elif len(column_names) == 1:
        # Unsupervised datasets
        sent0_cname = column_names[0]
        sent1_cname = column_names[0]
    else:
        raise NotImplementedError

    def prepare_features(examples):
        # padding = longest (default)
        #   If no sentence in the batch exceed the max length, then use
        #   the max sentence length in the batch, otherwise use the 
        #   max sentence length in the argument and truncate those that
        #   exceed the max length.
        # padding = max_length (when pad_to_max_length, for pressure test)
        #   All sentences are padded/truncated to data_args.max_seq_length.
        total = len(examples[sent0_cname])

        # Avoid "None" fields 
        for idx in range(total):
            if examples[sent0_cname][idx] is None:
                examples[sent0_cname][idx] = " "
            if examples[sent1_cname][idx] is None:
                examples[sent1_cname][idx] = " "
        
        sentences = examples[sent0_cname] + examples[sent1_cname]

        # If hard negative exists
        if sent2_cname is not None:
            for idx in range(total):
                if examples[sent2_cname][idx] is None:
                    examples[sent2_cname][idx] = " "
            sentences += examples[sent2_cname]

        sent_features = tokenizer(
            sentences,
            max_length=data_args.max_seq_length,
            truncation=True,
            padding="max_length" if data_args.pad_to_max_length else False,
        )

        features = {}
        if sent2_cname is not None:
            for key in sent_features:
                features[key] = [[sent_features[key][i], sent_features[key][i+total], sent_features[key][i+total*2]] for i in range(total)]
        else:
            for key in sent_features:
                features[key] = [[sent_features[key][i], sent_features[key][i+total]] for i in range(total)]
            
        return features

    if training_args.do_train:
        train_dataset = datasets["train"].map(
            prepare_features,
            batched=True,
            num_proc=data_args.preprocessing_num_workers,
            remove_columns=column_names,
            load_from_cache_file=not data_args.overwrite_cache,
        )

    # Data collator
    @dataclass
    class OurDataCollatorWithPadding:

        tokenizer: PreTrainedTokenizerBase
        padding: Union[bool, str, PaddingStrategy] = True
        max_length: Optional[int] = None
        pad_to_multiple_of: Optional[int] = None
        mlm: bool = True
        mlm_probability: float = 0.15
        edit_type: str = "replace"  # --edit_type; "replace" = released DiffCSE masking (mask_tokens)
        edit_max_length: Optional[int] = None  # --max_seq_length: cap on the length of an inserted-into sentence

        def __call__(self, features: List[Dict[str, Union[List[int], List[List[int]], torch.Tensor]]]) -> Dict[str, torch.Tensor]:
            special_keys = ['input_ids', 'attention_mask', 'token_type_ids', 'mlm_input_ids', 'mlm_labels',
                            'edit_input_ids', 'edit_attention_mask', 'edit_labels', 'edit_kind']
            bs = len(features)
            if bs > 0:
                num_sent = len(features[0]['input_ids'])
            else:
                return
            flat_features = []
            for feature in features:
                for i in range(num_sent):
                    flat_features.append({k: feature[k][i] if k in special_keys else feature[k] for k in feature})

            batch = self.tokenizer.pad(
                flat_features,
                padding=self.padding,
                max_length=self.max_length,
                pad_to_multiple_of=self.pad_to_multiple_of,
                return_tensors="pt",
            )
            if self.edit_type == "replace":
                batch["mlm_input_ids"], batch["mlm_labels"] = self.mask_tokens(batch["input_ids"])
            else:
                batch.update(self.edit_tokens(batch["input_ids"], batch["attention_mask"]))

            batch = {k: batch[k].view(bs, num_sent, -1) if k in special_keys else batch[k].view(bs, num_sent, -1)[:, 0] for k in batch}

            if "label" in batch:
                batch["labels"] = batch["label"]
                del batch["label"]
            if "label_ids" in batch:
                batch["labels"] = batch["label_ids"]
                del batch["label_ids"]

            return batch
        
        def mask_tokens(
            self, inputs: torch.Tensor, special_tokens_mask: Optional[torch.Tensor] = None
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            """
            Prepare masked tokens inputs/labels for masked language modeling: 80% MASK, 10% random, 10% original.
            """
            inputs = inputs.clone()
            labels = inputs.clone()
            # We sample a few tokens in each sequence for MLM training (with probability `self.mlm_probability`)
            probability_matrix = torch.full(labels.shape, self.mlm_probability if self.tokenizer.custom_mlm_prob == None else self.tokenizer.custom_mlm_prob)
            if special_tokens_mask is None:
                special_tokens_mask = [
                    self.tokenizer.get_special_tokens_mask(val, already_has_special_tokens=True) for val in labels.tolist()
                ]
                special_tokens_mask = torch.tensor(special_tokens_mask, dtype=torch.bool)
            else:
                special_tokens_mask = special_tokens_mask.bool()

            probability_matrix.masked_fill_(special_tokens_mask, value=0.0)
            masked_indices = torch.bernoulli(probability_matrix).bool()
            labels[~masked_indices] = -100  # We only compute loss on masked tokens

            # 80% of the time, we replace masked input tokens with tokenizer.mask_token ([MASK])
            indices_replaced = torch.bernoulli(torch.full(labels.shape, 0.8)).bool() & masked_indices
            inputs[indices_replaced] = self.tokenizer.convert_tokens_to_ids(self.tokenizer.mask_token)

            # 10% of the time, we replace masked input tokens with random word
            indices_random = torch.bernoulli(torch.full(labels.shape, 0.5)).bool() & masked_indices & ~indices_replaced
            random_words = torch.randint(len(self.tokenizer), labels.shape, dtype=torch.long)
            inputs[indices_random] = random_words[indices_random]

            # The rest of the time (10% of the time) we keep the masked input tokens unchanged
            return inputs, labels

        def edit_tokens(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> Dict[str, torch.Tensor]:
            """
            Insert / delete / mixed edits (our reconstruction of the paper's Table 4 edits; see code/diffcse/PATCHES.md).
            For each row (one view of one sentence: [CLS] content [SEP] pad...) with n content tokens, the number of
            edits is k = ratio * n with stochastic rounding (expectation exactly ratio * n), ratio = --masking_ratio.
            - insert: k [MASK] tokens at uniformly random positions among the n + k content slots (the generator
              fills them in the model); label 1 on inserted tokens. If n + k + 2 > edit_max_length, trailing content
              tokens are dropped so the edited sentence fits.
            - delete: k of the n content tokens deleted uniformly (k <= n - 1, so one content token stays); label 1 on
              each remaining token (incl. [SEP]) whose immediately preceding original token was deleted.
            - all: each row draws replace / insert / delete uniformly; replace rows use mask_tokens (released masking)
              and get their labels from the generator output in the model.
            [CLS] and [SEP] are never edited; padding has label 0 and attention 0.
            Returns edit_input_ids, edit_attention_mask, edit_labels (rows, width) and edit_kind (rows,).
            """
            ratio = self.mlm_probability if self.tokenizer.custom_mlm_prob == None else self.tokenizer.custom_mlm_prob
            n_rows = input_ids.size(0)
            if self.edit_type == "all":
                kinds = torch.randint(3, (n_rows,))
                replace_ids, _ = self.mask_tokens(input_ids)
            else:
                kinds = torch.full((n_rows,), EDIT_INSERT if self.edit_type == "insert" else EDIT_DELETE, dtype=torch.long)
            mask_id = self.tokenizer.mask_token_id
            rows, row_labels = [], []
            for i, kind in enumerate(kinds.tolist()):
                n_tok = int(attention_mask[i].sum())
                if kind == EDIT_REPLACE:
                    rows.append(replace_ids[i, :n_tok].tolist())
                    row_labels.append([0] * n_tok)
                    continue
                ids = input_ids[i, :n_tok].tolist()
                cls_id, content, sep_id = ids[0], ids[1:-1], ids[-1]
                n = len(content)
                k = int(ratio * n)
                k += int(torch.rand(1).item() < ratio * n - k)
                if kind == EDIT_INSERT:
                    k = min(k, self.edit_max_length - 3)
                    content = content[:self.edit_max_length - 2 - k]
                    slots = len(content) + k
                    inserted = torch.zeros(slots, dtype=torch.bool)
                    inserted[torch.randperm(slots)[:k]] = True
                    inserted = inserted.tolist()
                    originals = iter(content)
                    rows.append([cls_id] + [mask_id if ins else next(originals) for ins in inserted] + [sep_id])
                    row_labels.append([0] + [int(ins) for ins in inserted] + [0])
                else:
                    k = min(k, max(n - 1, 0))
                    deleted = torch.zeros(n, dtype=torch.bool)
                    deleted[torch.randperm(n)[:k]] = True
                    deleted = deleted.tolist()
                    row, labels = [cls_id], [0]
                    for j, token in enumerate(content):
                        if not deleted[j]:
                            row.append(token)
                            labels.append(int(j > 0 and deleted[j - 1]))
                    rows.append(row + [sep_id])
                    row_labels.append(labels + [int(n > 0 and deleted[-1])])
            width = max(len(row) for row in rows)
            pad_id = self.tokenizer.pad_token_id
            return {
                "edit_input_ids": torch.tensor([row + [pad_id] * (width - len(row)) for row in rows], dtype=torch.long),
                "edit_attention_mask": torch.tensor([[1] * len(row) + [0] * (width - len(row)) for row in rows], dtype=torch.long),
                "edit_labels": torch.tensor([labels + [0] * (width - len(labels)) for labels in row_labels], dtype=torch.long),
                "edit_kind": kinds,
            }

    data_collator = default_data_collator if data_args.pad_to_max_length else OurDataCollatorWithPadding(
        tokenizer, edit_type=model_args.edit_type, edit_max_length=data_args.max_seq_length)

    trainer = CLTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset if training_args.do_train else None,
        tokenizer=tokenizer,
        data_collator=data_collator,
    )
    trainer.model_args = model_args
    trainer.data_args = data_args  # part of the run fingerprint checked by --resume_dir

    # Training
    if training_args.do_train:
        model_path = (
            model_args.model_name_or_path
            if (model_args.model_name_or_path is not None and os.path.isdir(model_args.model_name_or_path))
            else None
        )
        train_result = trainer.train(model_path=model_path)
        trainer.save_model()  # Saves the tokenizer too for easy upload

        output_train_file = os.path.join(training_args.output_dir, "train_results.txt")
        if trainer.is_world_process_zero():
            with open(output_train_file, "w") as writer:
                logger.info("***** Train results *****")
                for key, value in sorted(train_result.metrics.items()):
                    logger.info(f"  {key} = {value}")
                    writer.write(f"{key} = {value}\n")

            # Need to save the state, since Trainer.save_model saves only the tokenizer with the model
            trainer.state.save_to_json(os.path.join(training_args.output_dir, "trainer_state.json"))

    # Evaluation
    results = {}
    if training_args.do_eval:
        logger.info("*** Evaluate ***")
        results = trainer.evaluate(eval_senteval_transfer=True)

        output_eval_file = os.path.join(training_args.output_dir, "eval_results.txt")
        if trainer.is_world_process_zero():
            with open(output_eval_file, "w") as writer:
                logger.info("***** Eval results *****")
                for key, value in sorted(results.items()):
                    logger.info(f"  {key} = {value}")
                    writer.write(f"{key} = {value}\n")

    return results

def _mp_fn(index):
    # For xla_spawn (TPUs)
    main()


if __name__ == "__main__":
    main()
