"""S7 phase 2: ORIGINAL synthetic task (steer/data/synthetic_users, format task) with more users/seeds for the cross-model
cells (j2sp). base / steer_ttl (Dopamine) / lora_ttl (r8), original HPs, scored v1+v2 via exp.common.gen.evaluate_generation_v2
(archived per-prompt greedy path). Data seed = run seed, as in steer/scripts/run_steer.py (DataHP(seed=seed)).
Training code = exp.S7.run_ctx (copied from steer run_steer._adapt_steer / adapt_peft). Resumable.
Parity check (2026-11-10 20:48): SmolLM2 user 0 seed 0 base CE 3.22196 / acc 0.4125 and steer CE 0.004556 match archive/steer.db.
python -m exp.S7.run_orig --model qwen2.5-7b --users 0-99 --seeds 0,1 --shard 0 --nshards 4 --db runs/S7/orig.db
"""
import argparse, logging, time
from exp.common.gen import evaluate_generation_v2
from exp.common.writer import ResultWriter, hp_hash
from exp.S7.run_ctx import adapt_steer, reseed
from steer.baselines._peft_common import adapt_peft
from steer.baselines.lora_ttl import make_lora_model
from steer.common.config import MODELS, TrainHP, DataHP, layer_indices, task_axes
from steer.common.modeling import load_frozen_model
from steer.data.synthetic_users import make_user_data
from steer.eval import edge_metrics as em
from steer.eval.regression_eval import make_batches, teacher_forced_ce
from steer.models.steer import SteerController

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
log = logging.getLogger('S7.run_orig')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True); ap.add_argument('--users', default='0-99'); ap.add_argument('--seeds', default='0,1')
    ap.add_argument('--methods', default='base,steer_ttl,lora_ttl'); ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--nshards', type=int, default=1); ap.add_argument('--db', required=True); ap.add_argument('--device', default='cuda')
    a = ap.parse_args()
    lo, hi = map(int, a.users.split('-'))
    users = [u for u in range(lo, hi + 1) if u % a.nshards == a.shard]
    methods = a.methods.split(',')
    w = ResultWriter(a.db, 'S7'); dev = a.device
    base, tok = load_frozen_model(MODELS[a.model], device=dev)
    train = TrainHP(); _, scored = task_axes('format')
    L, H = len(base.model.layers), base.config.hidden_size

    def hp_of(m):
        h = {'method': m, 'task': 'format', 'n_train': 20, 'steps': train.steps, 'S7': 'orig-v1'}
        if m == 'steer_ttl': h.update(lr=train.lr, steer_layers='all')
        if m == 'lora_ttl': h.update(lora_r=8, lora_alpha=16, lr=train.lora_lr)
        return h

    def done(m, uid, seed):
        return w.conn.execute("SELECT 1 FROM runs WHERE stream='S7' AND variant='orig' AND method=? AND model=? AND user_id=?"
                              " AND seed=? AND hp_hash=?", (m, a.model, uid, seed, hp_hash(hp_of(m)))).fetchone() is not None

    def store(m, uid, seed, ce, g, npar, secs):
        met = {'eval_ce': ce, 'trainable_params': npar, 'adapt_seconds': secs, 'format_acc': g['format_acc'],
               'verbosity_match': g['verbosity_match'], 'style_match': g['style_match']}
        w.write(m, a.model, uid, seed, hp_of(m), met, variant='orig', task='format', gen=g)

    def gen(model, ud):
        return evaluate_generation_v2(model, tok, ud.eval_pairs, ud.axes, dev, gen_n=16, scored_axes=scored)

    for seed in [int(s) for s in a.seeds.split(',')]:
        data = DataHP(n_users=hi + 1, n_train=20, seed=seed)
        for uid in users:
            t0 = time.time()
            ud = make_user_data(uid, data, n_train=20, task='format')
            eb = make_batches(tok, ud.eval_pairs, train.max_len, dev, train.batch_size)
            if 'base' in methods and not done('base', uid, seed):
                store('base', uid, seed, teacher_forced_ce(base, eb), gen(base, ud), 0, 0.0)
            if 'steer_ttl' in methods and not done('steer_ttl', uid, seed):
                reseed(seed, uid, 1)
                ctrl = SteerController(base, layer_indices(L, 'all'), H, device=dev)
                with em.Stopwatch() as sw:
                    adapt_steer(base, tok, ctrl, ud.train_pairs, train, dev, seed)
                store('steer_ttl', uid, seed, teacher_forced_ce(base, eb), gen(base, ud), ctrl.num_trainable(), sw.seconds)
                ctrl.remove()
            if 'lora_ttl' in methods and not done('lora_ttl', uid, seed):
                reseed(seed, uid, 2)
                tl = TrainHP(lora_r=8, lora_alpha=16)
                peft = make_lora_model(base, tl)
                with em.Stopwatch() as sw:
                    adapt_peft(peft, tok, ud.train_pairs, tl, device=dev, seed=seed)
                npar = sum(p.numel() for p in peft.parameters() if p.requires_grad)
                store('lora_ttl', uid, seed, teacher_forced_ce(peft, eb), gen(peft, ud), npar, sw.seconds)
                base = peft.unload()
                if hasattr(base, 'peft_config'):
                    del base.peft_config
            log.info(f'{a.model} seed {seed} user {uid} done in {time.time() - t0:.1f}s')
    log.info('shard complete')


if __name__ == '__main__':
    main()
