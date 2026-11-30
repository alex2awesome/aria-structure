"""Approach 2: classifier-free guidance (static and scheduled).

Two logit streams come from the same frozen model at every decoding step:

    pos = [A]       the theme alone (+ the tokens generated so far)
    neg = [A][B]    theme followed by the interruption (+ the tokens generated so far)

and are mixed as

    logits = g(t) * logits_pos + (1 - g(t)) * logits_neg
           = logits_neg + g(t) * (logits_pos - logits_neg)

At g = 0 the model simply continues B; at g = 1 it follows the theme-only
stream; g > 1 extrapolates away from the interruption. *cfg-static* uses a
constant g; *cfg-sched* follows a schedule g(t) that holds on B and then eases
back to A (``smoothstep``).

The two contexts differ in length and Aria's KV cache lives on the model
layers, so two cache sets are kept on one model and swapped per branch at every
step (no weight copy). Cost is about 2x a normal decode; it is a single pass,
not best-of-N.
"""
import torch


def const(gamma):
    """Static guidance: the same weight at every step."""
    return lambda step, n: gamma


def ramp(hold, arrive, gmax=1.0):
    """g = 0 until fraction ``hold`` of the response, linear to ``gmax`` by ``arrive``."""
    def g(step, n):
        if n <= 1:
            return gmax
        f = step / (n - 1)
        if f <= hold:
            return 0.0
        if f >= arrive:
            return gmax
        return gmax * (f - hold) / (arrive - hold)
    return g


def smoothstep(hold, arrive, gmax=1.0):
    """Ease-in-out (sigmoid-shaped) version of ``ramp``; the cfg-sched schedule.

    ``hold == arrive`` gives a step schedule.
    """
    def g(step, n):
        if n <= 1:
            return gmax
        f = step / (n - 1)
        x = min(1.0, max(0.0, (f - hold) / max(arrive - hold, 1e-6)))
        return gmax * (x * x * (3 - 2 * x))
    return g


@torch.inference_mode()
def continue_from_cfg(model, tok, ctx_pos, ctx_neg, n_new, gamma_fn, temp=0.9,
                      min_p=0.04, ban_dim=True, device="cuda"):
    """Decode ``n_new`` tokens with guidance weight ``gamma_fn(step, n_new)``.

    ``ctx_pos`` / ``ctx_neg`` are token lists (``[A]`` and ``[A][B]``). Returns
    the generated tokens.
    """
    from aria.inference import sample_min_p
    from aria.inference.model_cuda import KVCache

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = model.cuda().eval()
    mc = model.model_config
    head_dim = mc.d_model // mc.n_heads

    ids_pos = tok.encode(list(ctx_pos))
    ids_neg = tok.encode(list(ctx_neg))
    lp, ln = len(ids_pos), len(ids_neg)
    max_total = max(lp, ln) + n_new + 1

    model.setup_cache(batch_size=1, max_seq_len=max_total, dtype=dtype)
    layers = model.model.encode_layers
    cache_pos = [layer.kv_cache for layer in layers]
    cache_neg = [KVCache(1, max_total, mc.n_heads, head_dim, dtype=dtype).cuda()
                 for _ in layers]

    def install(cache):
        for layer, kv in zip(layers, cache):
            layer.kv_cache = kv

    seq_pos = torch.full((1, max_total), tok.pad_id, dtype=torch.long, device=device)
    seq_neg = torch.full((1, max_total), tok.pad_id, dtype=torch.long, device=device)
    seq_pos[0, :lp] = torch.tensor(ids_pos, device=device)
    seq_neg[0, :ln] = torch.tensor(ids_neg, device=device)

    dim_id = tok.tok_to_id[tok.dim_tok]
    eos_id = tok.tok_to_id[tok.eos_tok]
    generated, at_pos, at_neg = [], lp, ln

    def forward(cache, seq, lo, hi):
        install(cache)
        return model.forward(idxs=seq[:, lo:hi],
                             input_pos=torch.arange(lo, hi, device=device))[:, -1]

    with torch.autocast("cuda", dtype=dtype), \
            torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        logits_pos = forward(cache_pos, seq_pos, 0, lp)      # prefill both contexts
        logits_neg = forward(cache_neg, seq_neg, 0, ln)
        for step in range(n_new):
            g = float(gamma_fn(step, n_new))
            logits = g * logits_pos + (1.0 - g) * logits_neg
            if ban_dim:
                logits[:, dim_id] = float("-inf")
            if temp > 0.0:
                probs = torch.softmax(logits / temp, dim=-1)
                nxt = int(sample_min_p(probs, min_p).flatten().item())
            else:
                nxt = int(torch.argmax(logits, dim=-1).item())
            generated.append(nxt)
            if nxt == eos_id or step == n_new - 1:
                break
            seq_pos[0, at_pos] = nxt
            seq_neg[0, at_neg] = nxt
            logits_pos = forward(cache_pos, seq_pos, at_pos, at_pos + 1)
            logits_neg = forward(cache_neg, seq_neg, at_neg, at_neg + 1)
            at_pos += 1
            at_neg += 1

    return tok.decode(generated)
