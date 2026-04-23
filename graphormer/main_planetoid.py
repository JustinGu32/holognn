"""Pretrain + adapt PEARL-Graphormer-Holo on Planetoid (Cora/Citeseer/PubMed).

Mirrors ../main_planetoid.py but swaps in PEARL + Graphormer for the expansion
map. Imports `data_planetoid` and `utils` from the parent package; does not
modify any file outside `graphormer/`.
"""

from pathlib import Path
from typing import Literal

import torch
import torch_geometric.transforms as T
import wandb
from tap import Tap
from torch_geometric.datasets import Planetoid

# Parent utilities — stable, unchanged.
from data_planetoid import planetoid_split_data
from models import PlanetoidEncoder
from utils import CooSampler, get_train_step, init_seed

from graphormer.layers import EdgePEEncoder, GraphormerStack
from graphormer.models import (
    GraphormerClassifier,
    GraphormerHolo,
    PlanetoidGraphormerEncoder,
)
from graphormer.pe import HoloPEARL

TaskType = Literal["node_pred", "link_pred"]


class Config(Tap):
    task: TaskType = "node_pred"
    pretrained_path: Path | None = None

    linear_classifier: bool = False
    seed: int = 42
    n_epochs: int = 1500
    lr: float = 0.01
    batch_size: int = 2**20
    dataset_name: Literal["cora", "citeseer", "pubmed"] = "cora"

    # Content encoder. 0 = identity (PEARL+transformer do all structural work).
    # >0 = a GCN with this many layers (same as parent HoloGNN's PlanetoidEncoder).
    encoder_layers: int = 2
    encoder_dropout: float = 0.0

    # PEARL
    pe_mode: Literal["random", "basis"] = "random"
    pe_num_samples: int = 20  # M
    pe_k: int = 8             # polynomial filter depth
    pe_dims: int = 16
    pe_mlp_nlayers: int = 1
    pe_mlp_hid: int = 16
    pe_mlp_out: int = 16
    pe_gin_layers: int = 3
    pe_gin_hidden: int = 64

    # Graphormer
    gf_n_layers: int = 2
    gf_num_heads: int = 4
    gf_d_model: int = 64
    gf_dropout: float = 0.0
    gf_no_ffn: bool = False
    pe_injection: Literal["bias", "concat"] = "bias"
    edge_pe_mode: Literal["scalar", "mlp"] = "scalar"


def build_tuple_encoder(cfg: Config, node_in_dim: int) -> GraphormerHolo:
    pearl = HoloPEARL(
        mode=cfg.pe_mode,
        num_samples=cfg.pe_num_samples,
        k=cfg.pe_k,
        mlp_nlayers=cfg.pe_mlp_nlayers,
        mlp_hid=cfg.pe_mlp_hid,
        mlp_out=cfg.pe_mlp_out,
        gin_layers=cfg.pe_gin_layers,
        gin_hidden=cfg.pe_gin_hidden,
        pe_dims=cfg.pe_dims,
    )
    transformer = GraphormerStack(
        n_layers=cfg.gf_n_layers,
        d_model=cfg.gf_d_model,
        num_heads=cfg.gf_num_heads,
        dropout=cfg.gf_dropout,
        edge_pe_mode=cfg.edge_pe_mode,
        use_ffn=not cfg.gf_no_ffn,
    )
    edge_pe_encoder = (
        EdgePEEncoder(cfg.pe_dims, cfg.gf_num_heads, mode=cfg.edge_pe_mode)
        if cfg.pe_injection == "bias"
        else None
    )
    return GraphormerHolo(
        pearl=pearl,
        transformer=transformer,
        node_in_dim=node_in_dim,
        d_model=cfg.gf_d_model,
        pe_injection=cfg.pe_injection,
        edge_pe_encoder=edge_pe_encoder,
    )


def main(cfg: Config):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    path = Path.cwd() / f"data/{cfg.dataset_name}"
    transform = T.Compose([T.NormalizeFeatures()])
    dataset = Planetoid(path, cfg.dataset_name, transform=transform)
    data = dataset[0].to(device)

    (
        ((train_data, train_y), (val_data, val_y), (test_data, test_y)),
        (loss_fn, metric_fn, init_metric, is_better),
    ) = planetoid_split_data(data, cfg.task)
    train_adj, val_adj, test_adj = train_data.adj_t, val_data.adj_t, test_data.adj_t

    out_dim = 1 if cfg.task == "link_pred" else dataset.num_classes

    if cfg.encoder_layers > 0:
        data_encoder = PlanetoidEncoder(
            in_channels=dataset.num_features,
            hidden_channels=cfg.gf_d_model,
            num_layers=cfg.encoder_layers,
            dropout=cfg.encoder_dropout,
        )
        encoder_out_dim = cfg.gf_d_model
    else:
        data_encoder = PlanetoidGraphormerEncoder()
        encoder_out_dim = dataset.num_features
    tuple_encoder = build_tuple_encoder(cfg, node_in_dim=encoder_out_dim)

    model = GraphormerClassifier(
        data_encoder,
        tuple_encoder,
        in_dim=cfg.gf_d_model,  # one group -> output dim = d_model
        out_dim=out_dim,
        linear_classifier=cfg.linear_classifier,
        train_head_only=cfg.pretrained_path is not None,
    )
    print(model)
    model = model.to(device)

    test_y_dl = CooSampler(
        test_y.indices(), test_y.values(), batch_size=test_y._nnz(), shuffle=False
    )
    # Dummy forward (parity with parent scripts; no lazy params here but harmless).
    _ = model(test_data, next(iter(test_y_dl))[0], test_adj)

    if cfg.pretrained_path is not None:
        my_dict = torch.load(cfg.pretrained_path, map_location=device)
        mlp_keys = [key for key in my_dict if key.startswith("mlp")]
        for key in mlp_keys:
            my_dict.pop(key)
        load_out = model.load_state_dict(my_dict, strict=False)
        assert len(load_out.unexpected_keys) == 0 and all(
            key.startswith("mlp") for key in load_out.missing_keys
        )

    if cfg.pretrained_path is None:
        # Weight decay on the structural parts (encoder + tuple_encoder), not the head.
        param_groups = []
        if cfg.encoder_layers > 0:
            param_groups.append(
                dict(params=model.data_encoder.parameters(), weight_decay=5e-4)
            )
        param_groups.append(
            dict(params=model.tuple_encoder.parameters(), weight_decay=5e-4)
        )
        param_groups.append(dict(params=model.mlp.parameters()))
        optimizer = torch.optim.Adam(param_groups, lr=cfg.lr)
    else:
        optimizer = torch.optim.Adam(model.mlp.parameters(), lr=cfg.lr)

    train_step = get_train_step(
        model, optimizer, loss_fn, sample_negatives=cfg.task == "link_pred"
    )

    train_y_dl = CooSampler(
        train_y.indices(), train_y.values(), batch_size=cfg.batch_size, shuffle=True
    )
    val_y_dl = CooSampler(
        val_y.indices(), val_y.values(), batch_size=val_y._nnz(), shuffle=False
    )

    @torch.inference_mode()
    def test(data, adj, y_dl):
        model.eval()
        preds, ys = [], []
        for y_coos, y_values in y_dl:
            preds.append(model(data, y_coos, adj))
            ys.append(y_values)
        return float(metric_fn(torch.vstack(preds), torch.vstack(ys)))

    best_val_metric, test_at_best_val = init_metric, init_metric
    for epoch in range(cfg.n_epochs):
        train_loss = train_step(train_data, train_adj, train_y_dl)
        train_loss /= len(train_y_dl)
        val_metric = test(val_data, val_adj, val_y_dl)
        test_metric = test(test_data, test_adj, test_y_dl)
        if is_better(val_metric, best_val_metric):
            best_val_metric = val_metric
            test_at_best_val = test_metric
            torch.save(model.state_dict(), wandb.config["model_checkpoint_path"])
        wandb.log(
            {
                f"Loss ({loss_fn.__name__})": train_loss,
                f"Val ({metric_fn.__name__})": val_metric,
                f"Test ({metric_fn.__name__})": test_metric,
                f"Test @ Best Val ({metric_fn.__name__})": test_at_best_val,
            }
        )
        print(
            f"Epoch: {epoch:04d}, Loss: {train_loss:.4f}, "
            f"Val: {val_metric:.4f}, Test: {test_metric:.4f} "
            f"Test @ Best Val {test_at_best_val:.4f}"
        )


if __name__ == "__main__":
    cfg = Config().parse_args()
    init_seed(cfg.seed)

    dict_cfg = cfg.as_dict()
    wandb.init(project="holo-graphormer", config=dict_cfg)
    if cfg.pretrained_path is not None:
        wandb.config.update({"pretrained_path_name": cfg.pretrained_path.name})
    wandb.config.update(
        {
            "model_checkpoint_path": str(
                (Path(wandb.run.dir) / f"graphormer-{cfg.task}.pt").absolute()
            )
        }
    )

    for k, v in dict_cfg.items():
        print(f"{k}: {v}")

    main(cfg)
