"""Architecture configurations independent of training inputs."""

from copy import deepcopy


def default_config(
    num_rois=450,
    time_steps=200,
    positional_mode="learnable",
    modality="fmri",
    graph_attention="first_hop",
):
    if modality not in {"fmri", "structural", "multimodal"}:
        raise ValueError("modality must be fmri, structural, or multimodal.")
    if positional_mode not in {"learnable", "gradient", "mixed"}:
        raise ValueError("positional_mode must be learnable, gradient, or mixed.")
    transformer = dict(
        dim=128,
        num_layers=6,
        num_heads=4,
        mlp_dim=512,
        positional_dropout=0.1,
        attention_dropout=0.1,
        projection_dropout=0.1,
        mlp_dropout=0.1,
    )
    config = {
        "num_rois": num_rois,
        "time_steps": time_steps,
        "fmri": modality != "structural",
        "structural": modality != "fmri",
    }
    if config["fmri"]:
        config.update(
            temporal={**transformer, "max_len": 5000},
            spatial={
                **transformer,
                "positional_init_std": 0.02,
                "positional_mode": positional_mode,
                "num_gradients": min(10, num_rois - 1),
            },
            temporal_decoder={"decoder_hidden_dim": 256, "decoder_dropout": 0.1},
            spatial_decoder={"decoder_hidden_dim": 256, "decoder_dropout": 0.1},
            context=dict(
                signal_dim=64,
                kernel_size=5,
                num_conv_blocks=2,
                dilation_growth=2,
                conv_dropout=0.1,
                decoder_hidden_dims=[32, 8],
                decoder_dropout=0.1,
                decode_chunk_size=200000,
            ),
            perceiver=dict(
                fmri_token_dim=64,
                latent_dim=128,
                num_heads=4,
                num_transformer_blocks=2,
                token_dropout=0.1,
                cross_attention_dropout=0.1,
                cross_projection_dropout=0.1,
                latent_attention_dropout=0.1,
                latent_projection_dropout=0.1,
                latent_mlp_dropout=0.1,
                decoder_hidden_dim=256,
                decoder_dropout=0.1,
            ),
        )
    if config["structural"]:
        config["graph"] = dict(
            dim=128,
            num_layers=8,
            num_heads=4,
            dropout=0.2,
            directed=False,
            attention_type=graph_attention,
            max_hops=2,
            diffusion_theta=0.1,
        )
    return deepcopy(config)
