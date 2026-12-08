from ..config import cfg
from .ar import AR
from .nar import NAR


def get_model(name):
    name = name.lower()

    if name.startswith("ar"):
        Model = AR
    elif name.startswith("nar"):
        Model = NAR
    else:
        raise ValueError("Model name should start with AR or NAR.")

    kwargs = dict(
        backbone=cfg.backbone,
        mamba_kwargs=dict(
            d_state=cfg.mamba_d_state,
            d_conv=cfg.mamba_d_conv,
            expand=cfg.mamba_expand,
        ),
        mamba_legacy_residual=cfg.mamba_legacy_residual,
    )

    if "-quarter" in name:
        model = Model(
            cfg.num_tokens,
            d_model=256,
            n_heads=4,
            n_layers=12,
            **kwargs,
        )
    elif "-half" in name:
        model = Model(
            cfg.num_tokens,
            d_model=512,
            n_heads=8,
            n_layers=12,
            **kwargs,
        )
    else:
        if name not in ["ar", "nar"]:
            raise NotImplementedError(name)

        model = Model(
            cfg.num_tokens,
            d_model=1024,
            n_heads=16,
            n_layers=12,
            **kwargs,
        )

    return model
