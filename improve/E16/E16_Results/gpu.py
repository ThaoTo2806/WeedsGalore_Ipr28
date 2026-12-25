from pathlib import Path
import os,sys,hashlib,io,zipfile,types,json,csv,torch,numpy as np
from argparse import Namespace
O=Path.cwd()
info=json.loads((O/'setup.json').read_text())
REPO=Path(info['repo'])
E1_ROOT=REPO/'improve/WeedsGalore_E1_LODO_Official_140runs'
sys.path.insert(0,str(REPO/'src'))
from ccmc_common import build_model
from datasets import WeedsGaloreDataset
def build_net(flags,device):return build_model(Namespace(**flags))
def require(x,m):
    if not x:raise RuntimeError(m)
def sha(path):
    h = hashlib.sha256()

    with Path(path).open("rb") as f:
        for block in iter(
            lambda: f.read(4 * 1024 * 1024),
            b""
        ):
            h.update(block)

    return h.hexdigest()


def load_weights(row):

    path = Path(row.checkpoint)

    if row.member:

        with zipfile.ZipFile(path) as z:
            payload = z.read(row.member)

        actual = hashlib.sha256(payload).hexdigest()

        require(
            actual == row.checkpoint_sha256,
            f"Archived checkpoint SHA mismatch: {path}"
        )

        source = io.BytesIO(payload)

    else:

        require(
            sha(path) == row.checkpoint_sha256,
            f"Checkpoint SHA mismatch: {path}"
        )

        source = path

    state = torch.load(
        source,
        map_location="cpu",
        weights_only=False,
    )

    if isinstance(state, dict):
        for key in [
            "state_dict",
            "model_state_dict",
            "model",
            "net",
        ]:
            if key in state and isinstance(state[key], dict):
                state = state[key]
                break

    require(
        isinstance(state, dict) and len(state) > 0,
        "Invalid checkpoint structure"
    )

    if all(k.startswith("module.") for k in state):
        state = {
            k[len("module."):]: v
            for k, v in state.items()
        }

    return state


def get_model(row, device):

    config_path = (
        E1_ROOT / "training_metadata"
        / row.arm / row.fold
        / f"seed{row.seed}"
        / "run_config.json"
    )

    require(
        config_path.is_file(),
        f"Missing configuration: {config_path}"
    )

    run = json.loads(
        config_path.read_text(encoding="utf-8")
    )

    flags = dict(run["flags"])

    require(
        run["fold_id"] == row.fold,
        "Training fold mismatch"
    )

    if "seed" in flags:
        require(
            int(flags["seed"]) == int(row.seed),
            "Training seed mismatch"
        )

    require(
        flags["backbone"] == "b2",
        "Expected MiT-B2"
    )

    require(
        flags["in_channels"] == 5
        and flags["num_classes"] == 3,
        "Unexpected input/output configuration"
    )

    require(
        flags.get("input_norm", "none") in [
            "none", "", None
        ],
        "Unexpected input normalization"
    )

    require(
        flags.get("best_ckpt_source") == "ema",
        "Expected EMA checkpoint"
    )

    cfg = json.loads(
        (REPO / "configs" / "lodo_q2.json")
        .read_text(encoding="utf-8")
    )

    expected_flags = cfg["arms"][row.arm]

    for key, expected in expected_flags.items():

        require(
            flags.get(key) == expected,
            f"{row.arm}: flag mismatch {key}: "
            f"{flags.get(key)} vs {expected}"
        )

    model = build_net(flags, device)

    state = load_weights(row)

    model.load_state_dict(state, strict=True)
    del state

    model = model.to(device)
    model.eval()

    return model, flags, config_path


torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
torch.backends.cudnn.benchmark=False
device=torch.device('cuda:0')
jobs=info['jobs']
for j in jobs[int(sys.argv[1])::int(sys.argv[2])]:
    row=Namespace(**j);key=row.key;dst=O/'masks'/(key+'.npz')
    if dst.exists():
        with np.load(dst) as z:
            assert z['sha'].item()==row.checkpoint_sha256 and z['bits'].shape==(len(row.names),45000)
            assert list(z['names'])==row.names
        print('REUSE',key);continue
    model,flags,config=get_model(row,device)
    ds=WeedsGaloreDataset(dataset_path=info['dataset'],dataset_size=None,in_bands=5,num_classes=3,
        is_training=False,split='test',augmentation=False,split_dir=str(O/'splits_lodo'/row.fold))
    ds.img_list=np.array(row.names);ds.dataset_size=len(row.names)
    bits=[]
    with torch.inference_mode():
        for i,n in enumerate(row.names):
            x=torch.as_tensor(np.ascontiguousarray(ds[i][0]),device=device,dtype=torch.float32)[None]
            assert x.shape==(1,5,600,600) and torch.isfinite(x).all()
            y=model(x)
            assert y.shape==(1,3,600,600) and torch.isfinite(y).all()
            bits.append(np.packbits((y.argmax(1)[0]==2).cpu().numpy()))
    tmp=dst.with_suffix('.tmp')
    with tmp.open('wb') as f:np.savez_compressed(f,bits=np.stack(bits),names=row.names,sha=row.checkpoint_sha256)
    tmp.replace(dst)
    print('PASS',key,len(bits),flush=True)
    del model,x,y
