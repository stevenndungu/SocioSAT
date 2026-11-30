# finetune_model_setup.py

import inspect

import torch
from models.fds import LitLandsatNlTemporal


def configure_model_for_finetuning(
    checkpoint_path: str,
    lr_temporal: float,      # pretrained parts: ViT backbone, temporal transformer, mlp_head
    num_layers_to_freeze: int,
    dropout_rate: float = 0.5,
    scheduler_patience: int = 15,
    train_tau: float = 0.5,
    weight_decay: float = 0.01,
    lr_head: float = 1e-4    # new building fusion head
) -> LitLandsatNlTemporal:
    """
    Builds the model from the pretrained checkpoint and prepares it for fine-tuning.
    The patch embedding and the first num_layers_to_freeze ViT blocks stay frozen;
    the remaining blocks, the temporal transformer and the heads are trained.
    """
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    hparams = dict(checkpoint.get('hyper_parameters', {}))
    hparams.update(
        num_layers_to_freeze=num_layers_to_freeze,
        dropout_rate=dropout_rate,
        lr_temporal=lr_temporal,
        lr_head=lr_head,
        weight_decay=weight_decay,
        scheduler_patience=scheduler_patience,
        train_tau=train_tau,
        backbone_path=None,  # backbone weights come from the checkpoint's state_dict
    )
    accepted = set(inspect.signature(LitLandsatNlTemporal.__init__).parameters) - {'self', 'args', 'kwargs'}
    ignored = sorted(k for k in hparams if k not in accepted)
    if ignored:
        print(f" Checkpoint hyperparameters not used by this model version: {ignored}")
    model = LitLandsatNlTemporal(**{k: v for k, v in hparams.items() if k in accepted})
    _load_matching_weights(model, checkpoint['state_dict'])

    n_trained = len(model.model.backbone.blocks) - num_layers_to_freeze
    print(f" Unfreezing the last {n_trained} blocks of the ViT backbone...")
    for param in model.model.backbone.blocks[num_layers_to_freeze:].parameters():
        param.requires_grad = True

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f" Setup complete. Total trainable parameters: {trainable_params:,}")

    return model


def _load_matching_weights(model: torch.nn.Module, state_dict: dict) -> None:
    """
    Loads every checkpoint tensor whose name and shape match the model and reports what was
    loaded, what starts untrained and what was discarded. Stops if a backbone weight is missing.
    """
    own = model.state_dict()
    loadable = {k: v for k, v in state_dict.items() if k in own and own[k].shape == v.shape}
    mismatched = sorted(k for k, v in state_dict.items() if k in own and own[k].shape != v.shape)
    discarded = sorted(k for k in state_dict if k not in own)
    new = sorted(k for k in own if k not in loadable)
    model.load_state_dict(loadable, strict=False)

    def prefixes(keys):
        return sorted({'.'.join(k.split('.')[:3]) for k in keys})

    print(f" Loaded {len(loadable)} of {len(own)} tensors from the checkpoint.")
    if new:
        print(f" New (not in checkpoint, start untrained): {prefixes(new)}")
    if mismatched:
        print(f" Shape mismatch (checkpoint value ignored): {mismatched}")
    if discarded:
        print(f" Checkpoint tensors not used by this model: {discarded}")
    missing_backbone = [k for k in new if k.startswith('model.backbone.')]
    if missing_backbone:
        raise RuntimeError(f"Backbone weights missing from the checkpoint, e.g. {missing_backbone[:3]}")