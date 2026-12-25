"""E13. Launch from the repository root. No changes to the E1 network."""
import argparse
import hashlib
import json
import os
import sys
import random
import io
import zipfile
from PIL import Image
from pathlib import Path
from functools import lru_cache

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
import weedmap_evaluation as wm


def read(path):
    return Path(path).read_text(encoding='utf-8-sig')


def sha(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf8')
    tmp.replace(path)


C = json.loads(read(ROOT / 'configs/e13_weedmap.json'))
SCENES = C['adapt'] + [C['validation'], C['test']]
check(len(set(SCENES)) == len(SCENES), 'Scene overlap')
check(tuple(C['bands']) == wm.BANDS and C['valid_mask_code'] == 0, 'Band/mask change')
check(C['fewshot_fold'] in C['folds'], 'Unknown source fold')
VERSION = digest([C, *[sha(ROOT / 'src' / p) for p in [
    'weedmap_evaluation.py', 'nets/segformer.py', 'nets/spectral_llr.py',
    'ccmc_common.py', 'scripts/e13_common.py', 'scripts/e13_fewshot.py', 'scripts/e13_zeroshot.py']]])


def jobs(mode):
    for seed in C['seeds']:
        for fold in C['folds']:
            part = 1 + seed * len(C['folds']) + C['folds'].index(fold)
            for arm in C['arms']:
                budgets = [0] if mode == 'zero' else (
                    C['budgets'] if fold == C['fewshot_fold'] else [])
                for k in budgets:
                    yield dict(arm=arm, seed=seed, fold=fold, part=part, budget=k)


def key(j):
    return f"{j['arm']}_p{j['part']:02}_k{j['budget']:02}"


def pick(pool, seed, k):
    # The same nested prefixes are used across all arms.
    if k == 0:
        return []
    ids = sorted(pool)
    check(len(ids) >= k and len(ids) == len(set(ids)), 'Invalid adaptation pool')
    locked = [tuple(row[:2]) for row in C['historical_tiles'][str(seed)]]
    check(set(locked) <= set(ids), 'Historical E6 tiles missing')
    remaining = [p for p in ids if p not in locked]
    random.Random(C['sampling_seed'] + seed).shuffle(remaining)
    return (locked + remaining)[:k]


def folder(root, scene):
    options = [root / scene / scene, root / scene]
    paths = [p for p in options if (p / 'tile' / 'R').is_dir()]
    check(len(paths) == 1, f'Expected RedEdge/{scene}/[{scene}/]tile under {root}')
    return paths[0]


def tile(root, pair):
    scene, frame = pair
    base = folder(root, scene)
    t = wm.load_tile(base, frame, scene)
    check(t.image.shape == (5,360,480), f'Unexpected native tile shape: {pair}')
    # The historical release uses green color GT for crop, but iMap=10000.
    for band in C['bands']:
        with Image.open(base / 'tile' / band / (frame+'.png')) as im:
            check(np.asarray(im).dtype == np.uint8, 'Expected historical uint8 encoding')
    with Image.open(base / 'groundtruth' / f'{scene}_{frame}_GroundTruth_color.png') as im:
        color = np.asarray(im.convert('RGB'))
    y = color_target(color, t.raw_index_map, t.raw_mask)
    valid = wm.resolve_valid_pixels(t.raw_mask, valid_mask_code=C['valid_mask_code'])
    check(np.array_equal(valid, (t.image != 0).any(axis=0)),
          f'Unexpected validity mask vs five-band signal: {pair}')
    return t.image, y


def color_target(rgb, imap, mask):
    check(rgb.shape == (*imap.shape,3), 'Invalid color GT shape')
    y = np.full(imap.shape, -1, dtype=np.int64)
    for cls, color, code in [(0,(0,0,0),0),(1,(0,255,0),10000),(2,(255,0,0),2)]:
        pixels = np.all(rgb == color, axis=-1)
        check(np.all(imap[pixels] == code), 'Color/iMap disagreement')
        y[pixels] = cls
    check((y >= 0).all(), 'Unknown GT color')
    y[~wm.resolve_valid_pixels(mask,valid_mask_code=0)] = -1
    return y


def inventory(root, scenes):
    groups, hashes = {}, {}
    for scene in scenes:
        h = hashlib.sha256()
        groups[scene] = []
        support = np.zeros(3, dtype=np.int64)
        for frame in wm.discover_frames(folder(root, scene), scene):
            pair = (scene, frame)
            x, y = tile(root, pair)
            h.update(str((pair, x.shape)).encode())
            h.update(x.tobytes())
            h.update(y.tobytes())
            groups[scene].append(pair)
            support += np.bincount(y[y>=0],minlength=3)
        check([len(groups[scene]), *support.tolist()] == C['scene_support'][scene],
              f'Historical E5/E6 support mismatch {scene}: {support}')
        hashes[scene] = h.hexdigest()
        print(scene, len(groups[scene]), hashes[scene][:12], flush=True)
    return groups, hashes


@lru_cache(None)
def references(e1):
    refs = {}
    for p in (e1 / 'test_metrics').rglob('*summary.json'):
        d = json.loads(read(p))
        if d.get('arm') in C['arms'] and d.get('tta') == 'none' and 'ckpt_sha256' in d:
            idx = (d['arm'], d['fold'], int(d['seed']))
            refs.setdefault(idx, set()).add(d['ckpt_sha256'])
    return refs


@lru_cache(None)
def candidates(root):
    found = [(p, '') for p in sorted(root.rglob('best_val.pth'))]
    for p in sorted(root.rglob('*.zip')):
        try:
            with zipfile.ZipFile(p) as z:
                found.extend((p,n) for n in z.namelist()
                             if n.endswith('/best_val.pth'))
        except zipfile.BadZipFile:
            continue
    return found


@lru_cache(None)
def file_hash(path, member=''):
    if not member:
        return sha(path)
    with zipfile.ZipFile(path) as z, z.open(member) as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def checkpoint(e1, root, j):
    arm, fold, seed = j['arm'], j['fold'], j['seed']
    sub = Path(arm) / fold / f'seed{seed}'
    meta = e1 / 'training_metadata' / sub
    cfg = json.loads(read(meta / 'run_config.json'))
    f = cfg['flags']
    flags = json.loads(read(ROOT / 'configs/lodo_q2.json'))['arms'][arm]
    check(cfg['fold_id'] == fold and int(f['seed']) == seed, f'Wrong fold/seed {sub}')
    check(all(f.get(k) == v for k,v in flags.items()), f'Wrong E1 arm {sub}')
    check(f['backbone'] == 'b2' and f['in_channels'] == 5 and f['num_classes'] == 3
          and f.get('input_norm','none') in ('none',None,'')
          and f.get('llr_position','h2') == 'h2' and f['best_ckpt_source'] == 'ema',
          f'Unexpected E1 flags {sub}')
    refs = set(references(e1).get((arm,fold,seed), set()))
    summary = meta / 'run_summary.json'
    if summary.exists():
        refs.add(json.loads(read(summary))['best_val_sha256'])
    check(len(refs) == 1, f'Missing/conflicting E1 SHA {sub}')
    expected = refs.pop()
    for p, member in candidates(root):
        parts = Path(member).parts if member else p.parts
        if parts[-4:-1] == sub.parts and file_hash(p,member) == expected:
            return (p,member), expected, f
    raise FileNotFoundError(f'No SHA-matched {sub}/best_val.pth in {root}')


def build(source, flags, device, expected):
    import torch
    from argparse import Namespace
    from ccmc_common import build_model
    model = build_model(Namespace(**flags))
    path, member = source
    if member:
        with zipfile.ZipFile(path) as z:
            payload = z.read(member)
        check(hashlib.sha256(payload).hexdigest()==expected, 'Checkpoint SHA changed')
        path = io.BytesIO(payload)
    else:
        check(sha(path)==expected, 'Checkpoint SHA changed')
    state = torch.load(path, map_location='cpu', weights_only=True)
    for wrapper in ('state_dict','model_state_dict','model','net'):
        if isinstance(state,dict) and isinstance(state.get(wrapper),dict):
            state = state[wrapper]
            break
    check(isinstance(state,dict) and bool(state), 'Invalid checkpoint state')
    if all(k.startswith('module.') for k in state):
        state = {k[7:]:v for k,v in state.items()}
    model.load_state_dict({k:v for k,v in state.items()
                           if not k.endswith(('total_ops','total_params'))}, strict=True)
    return model.float().to(device).eval()


def metrics(cm):
    m = wm.metrics_from_confusion(cm)
    den = int(cm[2].sum() + cm[:,2].sum())
    m['WeedF1'] = 200 * int(cm[2,2]) / den if den else None
    return m


def forward(model, x, device):
    import torch
    z = model(torch.from_numpy(x[None]).to(device))
    check(z.shape == (1,3,*x.shape[-2:]) and torch.isfinite(z).all().item(),
          'Invalid logits')
    return z


def evaluate(model, root, pairs, device):
    import torch
    cm = np.zeros((3,3), dtype=np.int64)
    frames = {}
    model.eval()
    with torch.inference_mode():
        for pair in pairs:
            x,y = tile(root,pair)
            pred = forward(model,x,device).argmax(1)[0].cpu().numpy()
            counts = wm.confusion_matrix(y,pred)
            frames['/'.join(pair)] = counts.tolist()
            cm += counts
    check(cm.sum() > 0, 'Empty evaluation')
    return dict(cm=cm.tolist(), metrics=metrics(cm), frames=frames)


def run(mode, adapt=None):
    ap = argparse.ArgumentParser(description='E13 native resolution, FP32, no TTA')
    ap.add_argument('--rededge', required=True, type=Path, help='Tiles/RedEdge directory')
    ap.add_argument('--checkpoints', type=Path, default=Path('/kaggle/input'))
    ap.add_argument('--e1', type=Path, default=ROOT / C['e1'])
    ap.add_argument('--out', type=Path, default=Path('/kaggle/working/E13'))
    ap.add_argument('--arm', choices=C['arms'])
    ap.add_argument('--parts', type=int, nargs='+', help='E1 part IDs, 1-based')
    ap.add_argument('--budgets', type=int, nargs='+')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--confirm-exploratory', action='store_true', help='Acknowledge prior exposure of target scene 003')
    ap.add_argument('--check', action='store_true', help='Data and checkpoint audit only')
    ap.add_argument('--smoke', action='store_true', help='Strict load and one forward only')
    a = ap.parse_args()
    check(a.check or a.smoke or a.confirm_exploratory, 'Add --confirm-exploratory: scene 003 was previously evaluated')
    selected = [j for j in jobs(mode) if (not a.arm or j['arm']==a.arm)
                and (not a.parts or j['part'] in a.parts)
                and (not a.budgets or j['budget'] in a.budgets)]
    check(selected, 'Empty job selection. Few-shot parts are 1,5,9,13,17.')
    print('Jobs', len(selected), 'protocol', VERSION)
    root = a.rededge
    groups, hashes = inventory(root, SCENES if adapt else [C['test']])
    pool = [p for s in C['adapt'] for p in groups.get(s,[]) if (tile(root,p)[1]>=0).any()]
    if adapt:
        for seed in C['seeds']:
            for row in C['historical_tiles'][str(seed)]:
                _, y = tile(root, tuple(row[:2]))
                counts = np.bincount(y[y>=0],minlength=3).tolist()
                check([sum(counts),*counts] == row[2:], 'E6 tile label support mismatch')
    for j in selected:
        path, checksum, flags = checkpoint(a.e1, a.checkpoints, j)
        chosen = pick(pool,j['seed'],j['budget'])
        print(key(j), checksum[:12], flush=True)
        if a.check:
            continue
        import torch
        import transformers
        torch.manual_seed(C['sampling_seed'] + j['seed'])
        np.random.seed(C['sampling_seed'] + j['seed'])
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        info = dict(job=j, protocol=VERSION, data=hashes, checkpoint=checksum,
                    flags=digest(flags), tiles=[list(p) for p in chosen],
                    runtime=[str(torch.__version__),transformers.__version__,a.device])
        dest = a.out / 'runs' / (key(j)+'.json')
        if dest.exists() and not a.smoke:
            prev = json.loads(read(dest))
            check(prev['info']==info and prev.pop('sha256')==digest(prev),
                  f'Changed inputs or damaged result {dest}')
            print('RESUME: verified completed run')
            continue
        model = build(path,flags,a.device,checksum)
        if a.smoke:
            with torch.inference_mode():
                z = forward(model,tile(root,groups[C['test']][0])[0],a.device)
                print('SMOKE', tuple(z.shape), sum(p.numel() for p in model.parameters()))
                del z
        else:
            trace = adapt(model, root, chosen, groups[C['validation']],a.device,j) if adapt else {}
            result = dict(info=info, adaptation=trace,
                          test=evaluate(model,root,groups[C['test']],a.device))
            result['sha256'] = digest(result)
            write(dest,result)
            print('PASS', dest, result['test']['metrics'], flush=True)
        del model
