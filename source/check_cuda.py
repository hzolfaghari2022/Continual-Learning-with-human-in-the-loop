"""Fail fast on GPU/driver problems, never quietly substitute CPU."""
import argparse, json, os, sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/'core'))
import runtime_setup
import torch
import opensim
p=argparse.ArgumentParser();p.add_argument('--device',choices=['cpu','cuda','auto'],default='cuda');p.add_argument('--out',required=True);a=p.parse_args()
device='cuda' if a.device=='cuda' or (a.device=='auto' and torch.cuda.is_available()) else 'cpu'
if device=='cuda' and not torch.cuda.is_available():
    raise SystemExit('CUDA is unavailable. Install a CUDA-enabled PyTorch build in this environment and check nvidia-smi. No CPU fallback.')
net=torch.nn.Sequential(torch.nn.Linear(28,64),torch.nn.Tanh(),torch.nn.Linear(64,64),torch.nn.Tanh(),torch.nn.Linear(64,1)).to(device)
x=torch.randn(128,28,device=device);y=net(x);loss=y.square().mean();loss.backward()
torch.optim.Adam(net.parameters()).step()
if device=='cuda':
    torch.cuda.synchronize()
    assert y.is_cuda and all(p.is_cuda and p.grad.is_cuda for p in net.parameters())
assert torch.isfinite(loss).item()
info=dict(device=device,cuda_verified=device=='cuda',torch=torch.__version__,torch_cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0) if device=='cuda' else None,opensim=opensim.GetVersion(),forward_backward_optimizer_passed=True)
root=Path(a.out);root.mkdir(parents=True,exist_ok=True);(root/'cuda_preflight.json').write_text(json.dumps(info,indent=2),encoding='utf-8');print(json.dumps(info,indent=2),flush=True)
