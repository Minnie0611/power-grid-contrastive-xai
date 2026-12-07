"""Shared raw-waveform contrastive explainers; no training or SHAP dependency.

LIME is a fixed-grid, binary-mask weighted-ridge implementation of the local
linear surrogate objective, rather than the image/text adapters of lime.
"""
import ast
import time

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge

from contrastive_xai import ROOT, upstream_definitions

METHODS = ('IG', 'LIME', 'Occlusion')


class ExactNormalization(torch.autograd.Function):
    """Upstream NumPy forward; analytical population-standardization Jacobian.

    The backward differentiates the mathematical standardization, not IEEE-754
    rounding. Float32 channel reductions follow the exact upstream loop.
    """
    @staticmethod
    def forward(ctx, raw):
        array = raw.detach().cpu().numpy()
        normalized = array.copy()
        scales = np.ones((len(array), 1, 4), dtype=array.dtype)
        active = np.zeros_like(scales, dtype=bool)
        for i in range(len(array)):
            for c in range(4):
                mean, sd = array[i, :, c].mean(), array[i, :, c].std()
                if sd > 1e-8:
                    normalized[i, :, c] = (array[i, :, c] - mean) / sd
                    scales[i, 0, c] = sd
                    active[i, 0, c] = True
        y = torch.from_numpy(normalized).to(raw.device)
        ctx.save_for_backward(y, torch.from_numpy(scales).to(raw.device),
                              torch.from_numpy(active).to(raw.device))
        return y

    @staticmethod
    def backward(ctx, grad):
        y, sd, active = ctx.saved_tensors
        centered = grad - grad.mean(dim=1, keepdim=True)
        derivative = (centered - y * (grad*y).mean(dim=1, keepdim=True)) / sd
        return torch.where(active, derivative, grad)


class ExactRawModel(torch.nn.Module):
    def __init__(self, cnn):
        super().__init__()
        self.cnn = cnn.eval()
        self.cnn.requires_grad_(False)

    def forward(self, raw):
        return self.cnn(ExactNormalization.apply(raw).transpose(1, 2))


def predict(model, raw, batch=64):
    raw = np.asarray(raw, dtype=np.float32)
    with torch.no_grad():
        return np.concatenate([model(torch.from_numpy(raw[i:i+batch])).numpy()
                               for i in range(0, len(raw), batch)])


def masked_signals(x, reference, masks):
    # Feature order c*10 + time_window, exactly the same for all explainers.
    keep = np.repeat(np.asarray(masks).reshape(-1, 4, 10), 50, axis=2).transpose(0, 2, 1)
    return (reference[None] + keep*(x-reference)[None]).astype(np.float32)


def mask_scores(model, x, reference, masks, p, q):
    # Bound intermediate memory even for thousands of LIME masks.
    scores = []
    for i in range(0, len(masks), 64):
        logits = predict(model, masked_signals(x, reference, masks[i:i+64]))
        scores.extend((logits[:, p]-logits[:, q]).tolist())
    return np.asarray(scores)


def positive_top(scores, k=4):
    positive = np.flatnonzero(np.asarray(scores) > 0)
    return positive[np.argsort(-np.asarray(scores)[positive], kind='stable')][:k]


def compare_maps(a, b, k=4):
    aa, bb = set(positive_top(a, k)), set(positive_top(b, k))
    union = aa | bb
    return dict(top_jaccard=len(aa & bb)/len(union) if union else None,
                top_full_budget=len(aa)==k and len(bb)==k,
                rank_spearman=float(spearmanr(a, b).statistic) if np.std(a)>0 and np.std(b)>0 else None,
                sign_agreement=float(np.mean(np.sign(a)==np.sign(b))))


def ig(model, x, reference, p, q, steps=512):
    start = time.perf_counter()
    xt, bt = torch.from_numpy(x[None]), torch.from_numpy(reference[None])
    integral = torch.zeros_like(xt)
    for lower in range(0, steps+1, 32):
        indices = torch.arange(lower, min(lower+32, steps+1))
        alpha = indices.float()[:, None, None]/steps
        points = (bt+alpha*(xt-bt)).requires_grad_(True)
        logits = model(points)
        grads = torch.autograd.grad((logits[:, p]-logits[:, q]).sum(), points)[0]
        weight = torch.ones(len(indices)); weight[(indices==0)|(indices==steps)] = .5
        integral += (weight[:, None, None]*grads).sum(0, keepdim=True)
    attribution = ((xt-bt)*integral/steps).detach().numpy()[0]
    grid = attribution.reshape(10, 50, 4).sum(1).T.reshape(40)
    logits = predict(model, np.stack([x, reference]))
    endpoint = float((logits[0,p]-logits[0,q])-(logits[1,p]-logits[1,q]))
    residual = float(grid.sum()-endpoint)
    return grid, dict(seconds=time.perf_counter()-start, steps=steps,
        endpoint_gap=endpoint, completeness_residual=residual,
        convergence_flag=abs(residual)>max(.05,.01*abs(endpoint)))


def lime_design(seed, count=1024):
    rng = np.random.default_rng(seed)
    # Masks uniformly cover sizes 1..40, with random units at each size.
    # This includes near-input perturbations instead of only ~50% deletion.
    masks = np.ones((count,40), dtype=np.float64)
    for i in range(1,count):
        remove = int(rng.integers(1,41))
        masks[i,rng.choice(40, remove, replace=False)] = 0
    distance = np.sqrt((1-masks).mean(axis=1))
    weights = np.exp(-(distance**2)/(.35**2))
    return masks, weights


def lime(model, x, reference, p, q, seed, count=1024):
    start = time.perf_counter()
    masks, weights = lime_design(seed, count+256)
    targets = mask_scores(model,x,reference,masks,p,q)
    train, held = slice(0,count), slice(count,None)
    fit = Ridge(alpha=.1, fit_intercept=True).fit(masks[train], targets[train], sample_weight=weights[train])
    held_pred = fit.predict(masks[held])
    mean = np.average(targets[held],weights=weights[held])
    denominator = np.sum(weights[held]*(targets[held]-mean)**2)
    r2 = 1-np.sum(weights[held]*(targets[held]-held_pred)**2)/max(denominator,1e-12)
    return fit.coef_.copy(), dict(seconds=time.perf_counter()-start,
        weighted_holdout_r2=float(r2), weighted_train_r2=float(fit.score(masks[train],targets[train],sample_weight=weights[train])),
        local_prediction_error=float(fit.predict(np.ones((1,40)))[0]-targets[0]),
        fit_flag=bool(r2<.5), seed=int(seed), train_samples=count, holdout_samples=256,
        effective_train_samples=float(weights[train].sum()**2/(weights[train]**2).sum()))


def occlusion(model, x, reference, p, q):
    start = time.perf_counter()
    masks = np.ones((41,40)); masks[1:] -= np.eye(40)
    f = mask_scores(model,x,reference,masks,p,q)
    return f[0]-f[1:], dict(seconds=time.perf_counter()-start, window=50, stride=50)


def explain(model, x, reference, p, q, seed, lime_repeats=1, steps=512):
    values = {}; diagnostics = {}
    values['IG'], diagnostics['IG'] = ig(model,x,reference,p,q,steps)
    lime_maps = []; fits = []
    for repeat in range(lime_repeats):
        scores, fit = lime(model,x,reference,p,q,seed+repeat)
        lime_maps.append(scores); fits.append(fit)
    values['LIME'] = np.mean(lime_maps,axis=0)
    diagnostics['LIME'] = dict(fits=fits, repeat_maps=[v.tolist() for v in lime_maps],
        seconds=sum(v['seconds'] for v in fits), weighted_holdout_r2=float(np.mean([v['weighted_holdout_r2'] for v in fits])))
    values['Occlusion'], diagnostics['Occlusion'] = occlusion(model,x,reference,p,q)
    return values, diagnostics


def intervention_diagnostics(original, changed, scale):
    # Report discontinuities and signal range, not an unverifiable OOD label.
    boundaries = np.arange(50,500,50)
    jump_original = abs(original[boundaries]-original[boundaries-1])/scale
    jump_changed = abs(changed[boundaries]-changed[boundaries-1])/scale
    return dict(max_boundary_jump=float(jump_changed.max()),
        max_boundary_jump_increase=float((jump_changed-jump_original).max()),
        amplitude_p99_scaled=float(np.quantile(abs((changed-original)/scale),.99)))


def faithfulness(model, x, reference, maps, p, q, seed, budgets=(1,2,4,8), repeats=100):
    f = predict(model,x[None])[0]; original=float(f[p]-f[q])
    rng = np.random.default_rng(seed)
    scale = x.std(0).clip(1e-8)
    rows = {name:[] for name in maps}
    for k in budgets:
        random_masks = np.ones((repeats,40))
        for mask in random_masks:
            mask[rng.choice(40,k,replace=False)] = 0
        random_delta = original-mask_scores(model,x,reference,random_masks,p,q)
        for method,scores in maps.items():
            top = positive_top(scores,k)
            if len(top)<k:
                rows[method].append(dict(k=k,available=False,positive_count=int(np.sum(scores>0))))
                continue
            near = np.argsort(abs(scores),kind='stable')[:k]
            masks = np.ones((2,40)); masks[0,top]=0; masks[1,near]=0
            changed = masked_signals(x,reference,masks)
            logits=predict(model,changed); delta=original-(logits[:,p]-logits[:,q])
            rows[method].append(dict(k=k,available=True,top_delta=float(delta[0]),near_zero_delta=float(delta[1]),
                random_mean=float(random_delta.mean()),random_sd=float(random_delta.std()),
                top_minus_random=float(delta[0]-random_delta.mean()),top_minus_near=float(delta[0]-delta[1]),
                top_units=top.tolist(),near_units=near.tolist(),
                intervention=intervention_diagnostics(x,changed[0],scale)))
    return rows


def instrumented_generator():
    """Add read-only metadata and pre-fault snapshot to the original generator."""
    tree=ast.parse((ROOT/'rebuild_experiments.py').read_text(encoding='utf-8'))
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='generate_event')
    # Before the first class conditional, save background without consuming RNG.
    conditional=next(i for i,n in enumerate(fn.body) if isinstance(n,ast.If))
    snapshot=ast.parse("background = np.stack([Va.copy(), Vb.copy(), Vc.copy(), freq.copy()], axis=1)").body[0]
    fn.body.insert(conditional,snapshot)
    ret=fn.body[-1]
    ret.value=ast.Tuple(elts=[ret.value, ast.Call(func=ast.Name(id='locals',ctx=ast.Load()),args=[],keywords=[])],ctx=ast.Load())
    ast.fix_missing_locations(fn)
    scope={'np':np}
    exec(compile(ast.Module(body=[fn],type_ignores=[]),'instrumented_generator','exec'),scope)
    return scope['generate_event']
