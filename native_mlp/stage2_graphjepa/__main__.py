"""Standalone Stage 2 entrypoint; no edits to legacy native_mlp.main required."""
import argparse
import json
from ..main import _add_shared_checkpoint_args, _build_config_from_args, _parse_csv_tuple


def _parse_int_tuple(raw):
    if raw is None:
        return ()
    s = str(raw).strip()
    if not s or s.lower() == 'none':
        return ()
    vals = tuple(int(x.strip()) for x in s.split(',') if x.strip())
    if any(v <= 0 for v in vals):
        raise ValueError(f'All gaps must be positive integers, got {raw!r}')
    return vals


def main():
    parser = argparse.ArgumentParser(prog='python -m native_mlp.stage2_graphjepa')
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('selftest', help='CPU synthetic, native-teacher and dual-role Lorentz checks')
    p = sub.add_parser('train', help='Fit shared-basis 64D dual-role Lorentz Graph-JEPA')
    _add_shared_checkpoint_args(p)
    p.add_argument('--dictionary-ckpt')
    p.add_argument('--task-order', default='cars,mnist')
    p.add_argument('--layers', default='all')
    p.add_argument('--train-trajectories', type=int, default=96)
    p.add_argument('--val-trajectories', type=int, default=24)
    p.add_argument('--rollout-steps', type=int, default=3)
    p.add_argument('--candidates', type=int, default=8, help='Real source candidate atoms per group')
    p.add_argument('--target-nodes', type=int, default=128, help='Real enabled receiver atoms sampled BEFORE intervention; 0=all')
    p.add_argument('--eval-target-nodes', type=int, default=256, help='Independent validation receiver budget; 0=all')
    p.add_argument('--contexts-per-group', type=int, default=4, help='Distinct contexts averaged per fixed (U, V) group')
    p.add_argument('--eval-replicate-contexts', type=int, default=4, help='Independent replicate contexts per eval group')
    p.add_argument('--train-gaps', default='1', help='Comma-separated positive layer gaps for train/primary val (default: 1)')
    p.add_argument('--extra-eval-gaps', default='2', help='Comma-separated positive layer gaps for zero-shot eval (or none)')
    p.add_argument('--ref-images', type=int, default=32)
    p.add_argument('--gamma-min', type=float, default=.25)
    p.add_argument('--gamma-max', type=float, default=1.5)
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--batch-contexts', type=int, default=4)
    p.add_argument('--encode-chunk', type=int, default=256, help='Encoder chunk size for RW vectors')
    p.add_argument('--temperature', type=float, default=0.2)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--run-tag', default='v1')
    p.add_argument('--heldout-fraction', type=float, default=.10)
    r = sub.add_parser('region', help='Read a local region from the saved real-atom coordinate table')
    r.add_argument('--coords', required=True)
    r.add_argument('--layer', required=True, help='B1..B12')
    r.add_argument('--dict-id', type=int, required=True)
    r.add_argument('--radius', type=float)
    r.add_argument('--top-k', type=int)
    r.add_argument('--same-layer', action='store_true')
    r.add_argument('--role', choices=['full', 'write', 'read', 'write_to_read'], default='write')
    r.add_argument('--antipodal', action='store_true')
    g = sub.add_parser('extract-graph', help='Extract native 768D QuickGELU Dynamic-LN2 TWERA computational graph & audit')
    _add_shared_checkpoint_args(g)
    g.add_argument('--dictionary-ckpt')
    g.add_argument('--task-order', default='cars,mnist')
    g.add_argument('--layers', default='all')
    g.add_argument('--train-trajectories', type=int, default=96)
    g.add_argument('--val-trajectories', type=int, default=24)
    g.add_argument('--rollout-steps', type=int, default=3)
    g.add_argument('--candidates', type=int, default=8)
    g.add_argument('--target-nodes', type=int, default=128)
    g.add_argument('--eval-target-nodes', type=int, default=256)
    g.add_argument('--contexts-per-group', type=int, default=4)
    g.add_argument('--eval-replicate-contexts', type=int, default=4)
    g.add_argument('--train-gaps', default='1')
    g.add_argument('--extra-eval-gaps', default='2')
    g.add_argument('--ref-images', type=int, default=32)
    g.add_argument('--gamma-min', type=float, default=.25)
    g.add_argument('--gamma-max', type=float, default=1.5)
    g.add_argument('--seed', type=int, default=42)
    g.add_argument('--heldout-fraction', type=float, default=.10)
    g.add_argument('--min-lift', type=float, default=1.5)
    g.add_argument('--role-lift-thr', type=float, default=2.0)
    g.add_argument('--save-dense', action='store_true')
    g.add_argument('--run-tag', default='twera_attn_v1')
    sg = sub.add_parser('train-subgraph', help='Stage 2B: Subgraph-to-Subgraph AC Graph-JEPA in Lorentz-64D')
    _add_shared_checkpoint_args(sg)
    sg.add_argument('--dictionary-ckpt')
    sg.add_argument('--graph-ckpt', required=True)
    sg.add_argument('--task-order', default='cars,mnist')
    sg.add_argument('--layers', default='all')
    sg.add_argument('--train-trajectories', type=int, default=96)
    sg.add_argument('--val-trajectories', type=int, default=24)
    sg.add_argument('--rollout-steps', type=int, default=3)
    sg.add_argument('--target-nodes', type=int, default=128)
    sg.add_argument('--eval-target-nodes', type=int, default=256)
    sg.add_argument('--contexts-per-group', type=int, default=4)
    sg.add_argument('--eval-replicate-contexts', type=int, default=4)
    sg.add_argument('--ref-images', type=int, default=32)
    sg.add_argument('--gamma-min', type=float, default=.25)
    sg.add_argument('--gamma-max', type=float, default=1.5)
    sg.add_argument('--max-nodes', type=int, default=48)
    sg.add_argument('--hidden-dim', type=int, default=256)
    sg.add_argument('--pred-hidden-dim', type=int, default=512)
    sg.add_argument('--epochs', type=int, default=25)
    sg.add_argument('--lr', type=float, default=3e-4)
    sg.add_argument('--vicreg-weight', type=float, default=1.0)
    sg.add_argument('--sigreg-weight', type=float, default=None, help='Deprecated alias for --vicreg-weight')
    sg.add_argument('--batch-groups', type=int, default=8)
    sg.add_argument('--seed', type=int, default=42)
    sg.add_argument('--heldout-fraction', type=float, default=.10)
    sg.add_argument('--gap1-cache', default=None)
    sg.add_argument('--run-tag', default='ac_subgraph_v2')
    mk = sub.add_parser('train-masked', help='Stage 2B: Single-primitive adjacent-layer masked Graph-JEPA')
    _add_shared_checkpoint_args(mk)
    mk.add_argument('--dictionary-ckpt')
    mk.add_argument('--graph-ckpt', required=True)
    mk.add_argument('--gap1-cache', required=True)
    mk.add_argument('--task-order', default='cars,mnist')
    mk.add_argument('--layers', default='all')
    mk.add_argument('--hidden-dim', type=int, default=128)
    mk.add_argument('--pred-hidden-dim', type=int, default=192)
    mk.add_argument('--epochs', type=int, default=20)
    mk.add_argument('--dict-groups', type=int, default=192)
    mk.add_argument('--batch-groups', type=int, default=4)
    mk.add_argument('--recv-subsample', type=int, default=128)
    mk.add_argument('--lr', type=float, default=2e-4)
    mk.add_argument('--jepa-weight', type=float, default=0.08)
    mk.add_argument('--vicreg-weight', type=float, default=0.02)
    mk.add_argument('--seed', type=int, default=42)
    mk.add_argument('--run-tag', default='masked_subgraph_v6')
    o7 = sub.add_parser('oracle-v7', help='Stage 2B v7.0: Hyperbolic capacity oracles & RW compression diagnostics')
    _add_shared_checkpoint_args(o7)
    o7.add_argument('--dictionary-ckpt')
    o7.add_argument('--graph-ckpt', required=True)
    o7.add_argument('--gap1-cache', required=True)
    o7.add_argument('--task-order', default='cars,mnist')
    o7.add_argument('--layers', default='all')
    o7.add_argument('--oracle-steps', type=int, default=250)
    o7.add_argument('--rw-steps', type=int, default=800)
    o7.add_argument('--seed', type=int, default=42)
    o7.add_argument('--run-tag', default='v7_0_oracles')
    t7 = sub.add_parser('train-v7', help='Stage 2B v7: RW-Driven Directed Hyperbolic Graph-JEPA ablations & final')
    _add_shared_checkpoint_args(t7)
    t7.add_argument('--dictionary-ckpt')
    t7.add_argument('--graph-ckpt', required=True)
    t7.add_argument('--gap1-cache', required=True)
    t7.add_argument('--task-order', default='cars,mnist')
    t7.add_argument('--layers', default='all')
    t7.add_argument('--stage', choices=['ablations', 'final', 'all'], default='all')
    t7.add_argument('--ablation-epochs', type=int, default=4)
    t7.add_argument('--epochs', type=int, default=20)
    t7.add_argument('--hidden-dim', type=int, default=256)
    t7.add_argument('--lr', type=float, default=8e-4)
    t7.add_argument('--sim-steps', type=int, default=60)
    t7.add_argument('--dict-window-groups', type=int, default=110)
    t7.add_argument('--batch-groups', type=int, default=4)
    t7.add_argument('--seed', type=int, default=42)
    t7.add_argument('--run-tag', default='masked_subgraph_v7')
    args = parser.parse_args()
    if args.command == 'selftest':
        from .selftest import run_selftest
        result = run_selftest()
    elif args.command == 'region':
        from .regions import region
        layer = int(args.layer.upper().removeprefix('B')) - 1
        result = region(args.coords, layer, args.dict_id, radius=args.radius,
                        top_k=args.top_k, same_layer=args.same_layer,
                        role=args.role, antipodal=args.antipodal)
    elif args.command == 'extract-graph':
        if not 0 <= args.heldout_fraction < 1:
            parser.error('--heldout-fraction must be in [0,1)')
        train_gaps = _parse_int_tuple(args.train_gaps)
        extra_eval_gaps = _parse_int_tuple(args.extra_eval_gaps)
        if not train_gaps:
            parser.error('--train-gaps must contain at least one positive integer')
        from .graph import extract_and_audit_native_graph
        cfg = _build_config_from_args(args)
        c = cfg.stage2
        cfg.stage1.task_order = _parse_csv_tuple(args.task_order)
        c.dictionary_ckpt = args.dictionary_ckpt
        c.active_layers = _parse_csv_tuple(args.layers)
        c.train_trajectories = args.train_trajectories
        c.val_unseen_trajectories = args.val_trajectories
        c.rollout_group_steps = args.rollout_steps
        c.candidates_per_context = args.candidates
        c.ref_images_total = args.ref_images
        c.gamma_min = args.gamma_min
        c.gamma_max = args.gamma_max
        c.seed = args.seed
        c.heldout_primitive_fraction = args.heldout_fraction
        result = extract_and_audit_native_graph(
            cfg, target_nodes=args.target_nodes, eval_target_nodes=args.eval_target_nodes,
            contexts_per_group=args.contexts_per_group,
            eval_replicate_contexts=args.eval_replicate_contexts,
            train_gaps=train_gaps, extra_eval_gaps=extra_eval_gaps,
            min_lift=args.min_lift, role_lift_thr=args.role_lift_thr,
            save_dense=args.save_dense, run_tag=args.run_tag,
        )
    elif args.command == 'train-subgraph':
        from .subgraph_train import run_subgraph
        cfg = _build_config_from_args(args)
        c = cfg.stage2
        cfg.stage1.task_order = _parse_csv_tuple(args.task_order)
        c.dictionary_ckpt = args.dictionary_ckpt
        c.active_layers = _parse_csv_tuple(args.layers)
        c.train_trajectories = args.train_trajectories
        c.val_unseen_trajectories = args.val_trajectories
        c.rollout_group_steps = args.rollout_steps
        c.ref_images_total = args.ref_images
        c.gamma_min = args.gamma_min
        c.gamma_max = args.gamma_max
        c.seed = args.seed
        c.heldout_primitive_fraction = args.heldout_fraction
        result = run_subgraph(
            cfg, graph_ckpt=args.graph_ckpt,
            target_nodes=args.target_nodes, eval_target_nodes=args.eval_target_nodes,
            contexts_per_group=args.contexts_per_group,
            eval_replicate_contexts=args.eval_replicate_contexts,
            max_nodes=args.max_nodes, hidden_dim=args.hidden_dim,
            pred_hidden_dim=args.pred_hidden_dim, epochs=args.epochs,
            lr=args.lr, vicreg_weight=args.vicreg_weight,
            sigreg_weight=args.sigreg_weight,
            batch_groups=args.batch_groups, run_tag=args.run_tag,
            gap1_cache_path=args.gap1_cache,
        )
    elif args.command == 'train-masked':
        from .masked_jepa import run_masked_subgraph
        cfg = _build_config_from_args(args)
        c = cfg.stage2
        cfg.stage1.task_order = _parse_csv_tuple(args.task_order)
        c.dictionary_ckpt = args.dictionary_ckpt
        c.active_layers = _parse_csv_tuple(args.layers)
        c.seed = args.seed
        result = run_masked_subgraph(
            cfg, graph_ckpt=args.graph_ckpt, gap1_cache_path=args.gap1_cache,
            hidden_dim=args.hidden_dim, pred_hidden_dim=args.pred_hidden_dim,
            epochs=args.epochs, dict_groups_per_epoch=args.dict_groups,
            batch_groups=args.batch_groups, recv_subsample=args.recv_subsample,
            lr=args.lr, jepa_weight=args.jepa_weight,
            vicreg_weight=args.vicreg_weight, run_tag=args.run_tag,
        )
    elif args.command == 'oracle-v7':
        from .v7_directed import run_v7_oracles
        cfg = _build_config_from_args(args)
        c = cfg.stage2
        cfg.stage1.task_order = _parse_csv_tuple(args.task_order)
        c.dictionary_ckpt = args.dictionary_ckpt
        c.active_layers = _parse_csv_tuple(args.layers)
        c.seed = args.seed
        result = run_v7_oracles(
            cfg, graph_ckpt=args.graph_ckpt, gap1_cache_path=args.gap1_cache,
            oracle_steps=args.oracle_steps, rw_steps=args.rw_steps, run_tag=args.run_tag,
        )
    elif args.command == 'train-v7':
        from .v7_directed import run_v7_ablation_and_final
        cfg = _build_config_from_args(args)
        c = cfg.stage2
        cfg.stage1.task_order = _parse_csv_tuple(args.task_order)
        c.dictionary_ckpt = args.dictionary_ckpt
        c.active_layers = _parse_csv_tuple(args.layers)
        c.seed = args.seed
        result = run_v7_ablation_and_final(
            cfg, graph_ckpt=args.graph_ckpt, gap1_cache_path=args.gap1_cache,
            stage=args.stage, ablation_epochs=args.ablation_epochs,
            final_epochs=args.epochs, hidden_dim=args.hidden_dim, lr=args.lr,
            sim_steps=args.sim_steps, dict_window_groups=args.dict_window_groups,
            batch_groups=args.batch_groups, run_tag=args.run_tag,
        )
    else:
        if not 0 <= args.heldout_fraction < 1:
            parser.error('--heldout-fraction must be in [0,1)')
        if args.contexts_per_group < 1 or args.eval_replicate_contexts < 0:
            parser.error('--contexts-per-group >= 1 and --eval-replicate-contexts >= 0 required')
        train_gaps = _parse_int_tuple(args.train_gaps)
        extra_eval_gaps = _parse_int_tuple(args.extra_eval_gaps)
        if not train_gaps:
            parser.error('--train-gaps must contain at least one positive integer')
        from .train import run
        cfg = _build_config_from_args(args)
        c = cfg.stage2
        cfg.stage1.task_order = _parse_csv_tuple(args.task_order)
        c.dictionary_ckpt = args.dictionary_ckpt
        c.active_layers = _parse_csv_tuple(args.layers)
        c.train_trajectories = args.train_trajectories
        c.val_unseen_trajectories = args.val_trajectories
        c.rollout_group_steps = args.rollout_steps
        c.candidates_per_context = args.candidates
        c.ref_images_total = args.ref_images
        c.gamma_min = args.gamma_min
        c.gamma_max = args.gamma_max
        c.epochs = args.epochs
        c.lr = args.lr
        c.seed = args.seed
        c.heldout_primitive_fraction = args.heldout_fraction
        result = run(cfg, target_nodes=args.target_nodes, eval_target_nodes=args.eval_target_nodes,
                     contexts_per_group=args.contexts_per_group,
                     eval_replicate_contexts=args.eval_replicate_contexts,
                     temperature=args.temperature, batch_contexts=args.batch_contexts,
                     encode_chunk=args.encode_chunk, run_tag=args.run_tag,
                     train_gaps=train_gaps, extra_eval_gaps=extra_eval_gaps)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
