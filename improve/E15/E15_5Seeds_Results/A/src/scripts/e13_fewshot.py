"""E13 few-shot: same E6 optimizer and final-step rule, with an additional 10-tile budget."""
import random
from e13_common import C, check, tile, forward, evaluate, run

def adapt(model, root, selected, validation, device, job):
    import torch
    import torch.nn.functional as F
    check(len(selected)==job['budget'] and all(p[0] in C['adapt'] for p in selected),
          'Invalid adaptation selection')
    check(all(p[0]==C['validation'] for p in validation), 'Wrong validation scene')
    samples = [tile(root,p) for p in selected]
    counts = [[int((y==i).sum()) for i in range(3)] for _,y in samples]
    check(all(sum(n)>0 for n in counts), 'Empty selected tile')
    rng = random.Random(C['sampling_seed']+job['seed'])
    model.train()
    for p in model.parameters():
        p.requires_grad_(True)
    opt = torch.optim.AdamW(model.parameters(), lr=C['lr'], weight_decay=C['weight_decay'])
    order, losses, visits = [], [], []
    for step in range(1,C['steps']+1):
        if not order:
            order = list(range(len(samples)))
            rng.shuffle(order)
        i = order.pop()
        x,y = samples[i]
        opt.zero_grad(set_to_none=True)
        z = forward(model,x,device)
        target = torch.from_numpy(y[None]).to(device)
        loss = F.cross_entropy(z,target,ignore_index=-1)
        check(torch.isfinite(loss).item(), f'Nonfinite training loss at step {step}')
        loss.backward()
        opt.step()
        losses.append(float(loss.detach().cpu()))
        visits.append(i)
        if step % 10 == 0:
            print(f"  step {step}/{C['steps']} | loss {losses[-1]:.5f}",flush=True)
    # No validation-based model selection; no test data used to update parameters.
    del opt
    val = evaluate(model,root,validation,device)
    return dict(steps=C['steps'], checkpoint_rule=C['checkpoint_rule'],
                loss=losses, visits=visits, label_counts=counts,
                validation=val)

if __name__ == '__main__':
    run('few', adapt)
