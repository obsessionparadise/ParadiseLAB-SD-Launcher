"""Pure-logic tests (no ComfyUI, no GPU).  Run:  python test_pack_logic.py

Stubs `torch` / `comfy` only when they are not installed, so the same file also runs inside a real ComfyUI environment.
Covers: modular config merging (order independence), the mixed-family warning, gain_profile parsing, scheduler validation.
"""
import contextlib, importlib.util, io, math, os, sys, types

PKG_DIR = os.path.dirname(os.path.abspath(__file__))


def _stub_if_missing():
    try:
        import torch  # noqa: F401
    except ImportError:
        t = types.ModuleType("torch")
        t.Tensor = type("Tensor", (), {})
        t.is_tensor = lambda x: False
        t.float16 = "float16"
        sys.modules["torch"] = t
    try:
        import comfy.patcher_extension  # noqa: F401
    except ImportError:
        comfy = types.ModuleType("comfy")
        pe = types.ModuleType("comfy.patcher_extension")
        pe.WrappersMP = types.SimpleNamespace(DIFFUSION_MODEL="diffusion_model")
        comfy.patcher_extension = pe
        comfy._is_stub = True
        cutils, csd = types.ModuleType("comfy.utils"), types.ModuleType("comfy.sd")
        comfy.utils, comfy.sd = cutils, csd
        sys.modules.update({"comfy": comfy, "comfy.patcher_extension": pe, "comfy.utils": cutils, "comfy.sd": csd})


class FakeSampling:
    shift = 1.15
    def percent_to_sigma(self, p):
        return 1.0 - p


class FakeInner:
    pass


class FakeModel:
    """Just enough of ModelPatcher for attach(): clone(), model_options, wrapper registry, get_model_object()."""
    def __init__(self, shift=1.15, cls_name="Krea2"):
        self.model_options = {}
        self._wr = {}
        self.model = type(cls_name, (FakeInner,), {})()
        self._shift = shift
    def clone(self):
        import copy
        n = FakeModel(self._shift, type(self.model).__name__)
        n.model_options = copy.deepcopy(self.model_options)
        n._wr = dict(self._wr)
        return n
    def remove_wrappers_with_key(self, kind, key):
        self._wr.pop((kind, key), None)
    def add_wrapper_with_key(self, kind, key, fn):
        self._wr[(kind, key)] = fn
    def get_model_object(self, name):
        s = FakeSampling(); s.shift = self._shift; return s


def load_pkg():
    _stub_if_missing()
    spec = importlib.util.spec_from_file_location("k2pkg", os.path.join(PKG_DIR, "__init__.py"), submodule_search_locations=[PKG_DIR])
    mod = importlib.util.module_from_spec(spec)
    sys.modules["k2pkg"] = mod
    spec.loader.exec_module(mod)
    return mod


def captured(fn):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        out = fn()
    return out, buf.getvalue()


class CharTokenizer:
    """Character-level stand-in for the Qwen tokenizer: one token per character, so offsets are exact."""
    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        out = {"input_ids": [ord(c) for c in text]}
        if return_offsets_mapping:
            out["offset_mapping"] = [(i, i + 1) for i in range(len(text))]
        return out
    def decode(self, ids, **kw):
        return "".join(chr(i) for i in ids)


def test_phrase_and_loras(pkg):
    from k2pkg import phrase_layout as pl, phrase_encoder as pe, lora_selective as ls
    assert "Krea2AttentionWeightedPhraseEncoder" in pkg.NODE_CLASS_MAPPINGS
    assert "Krea2SelectiveLoraLoaderModelOnlyProjection" in pkg.NODE_CLASS_MAPPINGS and "Krea2TextPathDeltaIsolation" in pkg.NODE_CLASS_MAPPINGS
    # --- phrase parsing / row mapping (character tokenizer)
    pl._tokenizer = CharTokenizer()
    text = "a (red bicycle:1.5) beside (blue wall:0.7)."
    lay = pl._build_layout(text)
    assert lay["clean_text"] == "a red bicycle beside blue wall."
    w = lay["row_weights"]
    assert w.count(1.5) == len("red bicycle") and w.count(0.7) == len("blue wall"), (w.count(1.5), w.count(0.7))
    assert lay["token_count"] == len(lay["clean_text"]) + len(pl.KREA2_TEMPLATE_SUFFIX) and len(w) == lay["token_count"]
    first = lay["weighted_spans"][0]["row_indices"]
    assert "".join(lay["rows"][i]["piece"] for i in first) == "red bicycle"
    assert pl._build_layout("no weights here")["row_weights"].count(1.0) == len(pl._build_layout("no weights here")["row_weights"])
    for bad in ("(x:-1)", "( :2)"):
        try:
            pl._build_layout(bad)
            raise SystemExit(f"{bad!r} must be rejected")
        except ValueError:
            pass
    # --- log-bias maths
    biases, sel = pe._validated_log_biases([1.0, 2.0, 0.0])
    assert sel == [1, 2] and abs(biases[1] - 0.6931471805599453) < 1e-12 and biases[2] == pe.ZERO_WEIGHT_LOGIT_BIAS and biases[0] == 0.0
    try:
        pe._validated_log_biases([float("nan")]); raise SystemExit("nan weight must be rejected")
    except ValueError:
        pass
    # --- LoRA key classification
    C = ls.classify_key
    assert C("diffusion_model.txtfusion.projector.lora_A.weight") == "projection"
    assert C("lora_unet_txtfusion_projector.lora_down.weight") == "projection"
    assert C("diffusion_model.txtfusion.refiner_blocks.0.attn.wq.lora_B.weight") == "textfusion"
    assert C("diffusion_model.txtmlp.0.lora_A.weight") == "txtmlp"
    assert C("diffusion_model.blocks.3.attn.wq.lora_A.weight") == "other"
    # --- loaders with stubbed ComfyUI (only when ComfyUI itself is absent)
    if getattr(sys.modules.get("comfy"), "_is_stub", False):
        keys = ["diffusion_model.txtfusion.projector.lora_A.weight", "diffusion_model.txtfusion.refiner_blocks.0.x.lora_A.weight",
                "diffusion_model.txtmlp.0.lora_A.weight", "diffusion_model.blocks.0.attn.wq.lora_A.weight"]
        calls = []
        fp = types.ModuleType("folder_paths"); fp.get_full_path_or_raise = lambda kind, name: f"/x/{kind}/{name}"; fp.get_filename_list = lambda kind: ["a.safetensors"]
        sys.modules["folder_paths"] = fp
        sys.modules["comfy.utils"].load_torch_file = lambda path, safe_load=True: {k: object() for k in keys}
        def fake_load(model, clip, lora, sm, sc):
            calls.append((sorted(lora), sm, sc, clip)); return ("patched", None)
        sys.modules["comfy.sd"].load_lora_for_models = fake_load
        sel = ls.Krea2SelectiveLoraLoaderModelOnlyProjection()
        m, rep = sel.load("M", "a.safetensors", 0.8, False, True, False)
        assert m == "patched" and sorted(calls[-1][0]) == sorted([keys[1], keys[3]]) and calls[-1][1:] == (0.8, 0, None), calls[-1]   # projector + txtmlp dropped
        assert "projection" in rep and "found" in rep
        m, rep = ls.Krea2TextPathDeltaIsolation().load("M", "a.safetensors", 1.0, True, True)
        assert sorted(calls[-1][0]) == sorted([keys[0], keys[2]])
        m, rep = ls.Krea2TextPathDeltaIsolation().load("M", "a.safetensors", 1.0, False, False)
        assert m == "M" and "nothing left" in rep
        m, rep = sel.load("M", "a.safetensors", 0.0, True, True, True)
        assert m == "M" and "strength is 0" in rep
    # --- attention bias identity, only with real torch
    import torch
    if hasattr(torch, "randn"):
        torch.manual_seed(0)
        B, H, T, I, D = 1, 2, 5, 7, 16
        q, k, v = torch.randn(B, H, I, D), torch.randn(B, H, T + I, D), torch.randn(B, H, T + I, D)
        bias = [0.0, 0.5, -0.3, 0.0, 1.2]
        aq, ak, av, od, ad, sc = pe._augment_image_attention_qkv(q, k, v, T, bias)
        got = torch.softmax(sc * aq @ ak.transpose(-1, -2), -1) @ av
        ref_logits = (q @ k.transpose(-1, -2)) * sc
        ref_logits[..., :T] += torch.tensor(bias)
        ref = torch.softmax(ref_logits, -1) @ v
        assert torch.allclose(got[..., :od], ref, atol=1e-5) and ad % 8 == 0 and od == D
        print("attention-bias identity verified with real torch")


class _Mod:
    def forward(self, *a, **k):
        return "orig"


class _FakeTxtFusion(_Mod):
    layerwise_blocks = []
    projector = _Mod()
    refiner_blocks = []


class _FakeKrea2DM:
    txtlayers = 12
    txtdim = 2560

    def __init__(self):
        self.txtfusion, self.txtmlp, self.blocks = _FakeTxtFusion(), _Mod(), [_Mod() for _ in range(28)]


def _patched(obj):
    """True while `obj.forward` is replaced on the instance (i.e. while a patch is active)."""
    return "forward" in getattr(obj, "__dict__", {})


class _FakeExecutor:
    """Stands in for ComfyUI's WrapperExecutor; records what the 'model' saw while it ran."""
    def __init__(self, dm, fail=None):
        self.class_obj, self.fail, self.calls, self.seen = dm, fail, 0, []

    def __call__(self, *a, **k):
        self.calls += 1
        opts = k.get("transformer_options") or {}
        self.seen.append({"fusion": _patched(getattr(self.class_obj, "txtfusion", None)),
                          "mlp": _patched(getattr(self.class_obj, "txtmlp", None)),
                          "patches": (opts.get("patches") or {}).get("post_input")})
        if self.fail:
            raise self.fail
        return "result"


def _run(wrapper, dm, cfg, opts_extra=None, fail=None):
    opts = {"k": cfg, **(opts_extra or {})}
    ex = _FakeExecutor(dm, fail)
    out = wrapper(ex, "x", "t", "ctx", transformer_options=opts)
    return out, ex, opts


def test_engine(pkg):
    from k2pkg import _attention_weighting_layout as lay, advanced, attention_weighted_phrase as compat, modular, phrase_encoder as pe
    import math

    # ---- pure maths
    t = lay.taper_factor
    assert t(0.30, 0.45, 0.85, 0.0) == 1.0 and t(0.90, 0.45, 0.85, 0.0) == 0.0 and t(None, 0.45, 0.85, 0.0) == 1.0 and t(0.7, 0.45, 0.85, 1.0) == 1.0
    assert abs(t(0.65, 0.45, 0.85, 0.2) - (0.2 + 0.8 * 0.5)) < 1e-12 and t(0.65, 0.85, 0.45, 0.2) == t(0.65, 0.45, 0.85, 0.2)
    f = lay.fade_in_factor
    assert f(0.0, 0.25, 0.5) == 0.5 and f(0.25, 0.25, 0.5) == 1.0 and f(0.1, 0.0, 0.5) == 1.0 and f(None, 0.25, 0.5) == 1.0 and 0.5 < f(0.125, 0.25, 0.5) < 1.0
    assert lay.release_plan(28, 0.4, 0.3) == (11, 8) and lay.release_plan(28, 1.0, 0.3) is None and lay.release_plan(28, 0.95, 0.5) == (27, 1)
    assert lay.parse_layers("8, 9, 10, 99, 9", 28) == [8, 9, 10] and lay.parse_layers("", 28) == []
    assert lay.bounded_float("x", 2.0, 0, 5) == 2.0 and lay.bounded_float(float("nan"), 2.0, 0, 5) == 2.0 and lay.bounded_float(9, 2.0, 0, 5) == 5
    assert lay.parse_profile("") == tuple(lay.DEFAULT_PROFILE_12)
    assert lay.parse_profile(",".join(["100"] + ["1"] * 11))[0] == 50.0
    for bad in ("1,2,3", ",".join(["abc"] + ["1"] * 11), ",".join(["nan"] + ["1"] * 11)):
        try:
            lay.parse_profile(bad); raise SystemExit(f"parse_profile must reject {bad[:20]!r}")
        except ValueError:
            pass

    # ---- sigma table (Flux-style shift 1.15) and absolute progress of a partial pass
    e = math.exp(1.15)
    shift = lambda tt: e * tt / (1 + (e - 1) * tt)
    class MS:
        def percent_to_sigma(self, p): return shift(1.0 - p)
    class M:
        def get_model_object(self, name): return MS()
    table = lay.build_sigma_table(M())
    assert table is not None and abs(lay.sigma_to_abs_progress(shift(0.4), table) - 0.6) < 5e-3
    assert abs(lay.sigma_to_abs_progress(0.5) - 0.5) < 1e-12
    prog, sig = lay.step_progress({"sigmas": 0.5}, table)
    assert prog is not None and abs(prog - lay.sigma_to_abs_progress(0.5, table)) < 1e-12 and sig == 0.5
    assert lay.step_progress({}, table)[0] is None

    # ---- fade defaults: nodes that share the ORIGINAL pack's IDs default to the original (no fade); the new ones keep the fade
    opt = lambda cls: cls.INPUT_TYPES()["optional"]["late_floor"][1]["default"]
    assert opt(compat.ComfyUIKrea2TEnhancer) == 1.0 and opt(advanced.Krea2TEnhancerAdvanced) == 1.0
    assert opt(advanced.Krea2TEnhancerPro) == 0.0 and opt(advanced.Krea2TEnhancerLab) == 0.0
    assert modular.Krea2TFade.INPUT_TYPES()["required"]["late_floor"][1]["default"] == 0.0
    for cls in (compat.ComfyUIKrea2TEnhancer, advanced.Krea2TEnhancerAdvanced):
        cfg = cls().apply(FakeModel())[0].model_options["transformer_options"][cls.KEY]
        assert cfg["late_floor"] == 1.0, cls
    for cls in (advanced.Krea2TEnhancerPro, advanced.Krea2TEnhancerLab):
        cfg = cls().apply(FakeModel())[0].model_options["transformer_options"][cls.KEY]
        assert cfg["late_floor"] == 0.0, cls
    # Pro: a typo in gain_profile must not stop the run
    m, out = captured(lambda: advanced.Krea2TEnhancerPro().apply(FakeModel(), gain_profile="1,2,x"))
    assert "ignored" in out and m[0].model_options["transformer_options"][advanced.Krea2TEnhancerPro.KEY]["profile"] == tuple(lay.DEFAULT_PROFILE_12)

    # ---- wrapper behaviour with a fake executor (no tensors needed)
    wrapper = lay.make_wrapper("k", "T")
    base = {"enabled": True, "strength": 0.5, "text_scale": 1.0, "late_floor": 1.0}
    # non-Krea2 model: untouched, and the position fit must NOT be injected
    out, ex, opts = _run(wrapper, object(), {**base, "rope_train_grid": 128})
    assert out == "result" and ex.seen[0]["patches"] is None and "patches" not in opts
    # Krea2 layout: fusion patched during the call and restored afterwards
    dm = _FakeKrea2DM()
    out, ex, _ = _run(wrapper, dm, base)
    assert out == "result" and ex.seen == [{"fusion": True, "mlp": False, "patches": None}] and not _patched(dm.txtfusion)
    out, ex, _ = _run(wrapper, dm, {**base, "strength": 0.0})
    assert ex.seen == [{"fusion": False, "mlp": False, "patches": None}]
    out, ex, _ = _run(wrapper, dm, {**base, "strength": 0.0, "text_scale": 1.5})
    assert ex.seen == [{"fusion": False, "mlp": True, "patches": None}] and not _patched(dm.txtmlp)
    out, ex, opts = _run(wrapper, dm, {**base, "strength": 0.0, "rope_train_grid": 128})
    assert ex.seen[0]["patches"] and len(ex.seen[0]["patches"]) == 1 and "patches" not in opts       # fit active only during the call
    out, ex, _ = _run(wrapper, dm, {**base, "enabled": False})
    assert ex.seen == [{"fusion": False, "mlp": False, "patches": None}]
    # model errors propagate untouched (same object) and nothing stays patched
    boom = RuntimeError("boom")
    try:
        _run(wrapper, dm, base, fail=boom); raise SystemExit("model error must propagate")
    except RuntimeError as err:
        assert err is boom and not _patched(dm.txtfusion)
    # an internal bug falls back to the plain model exactly once; KREA2T_STRICT=1 re-raises it
    lay._STATE.pop("internal_errors", None)
    broken = {**base, "late_floor": 0.0, "taper_start": "abc"}
    (out, ex, _), printed = captured(lambda: _run(wrapper, dm, broken, {"sigmas": 0.5}))
    assert out == "result" and ex.calls == 1 and "INTERNAL ERROR" in printed and not _patched(dm.txtfusion)
    os.environ["KREA2T_STRICT"] = "1"
    try:
        _run(wrapper, dm, broken, {"sigmas": 0.5}); raise SystemExit("strict mode must raise")
    except ValueError:
        pass
    finally:
        del os.environ["KREA2T_STRICT"]

    # ---- fusion cache never serves a result when the weights cannot be fingerprinted
    class Opaque:
        def parameters(self): raise RuntimeError("no params")
    assert lay.FusionCache().key(Opaque(), None, None, ()) is None

    # ---- phrase encoder: plain prompts need neither the tokenizer folder nor tensors
    class FClip:
        def tokenize(self, text): return {"qwen3vl_4b": [[(ord(c), 1.0) for c in text]]}
        def encode_from_tokens_scheduled(self, tokens): return [["cond", {}]]
    class FModel:
        def get_model_object(self, name): return _FakeKrea2DM()
    node = pe.Krea2AttentionWeightedPhraseEncoder()
    mdl = FModel()
    out_model, cond, report = node.encode_and_patch(mdl, FClip(), "a plain prompt (with: no weight) here")
    assert out_model is mdl and cond == [["cond", {}]] and '"active": false' in report
    import importlib.util
    if importlib.util.find_spec("transformers") is None:
        from k2pkg import phrase_layout as _pl
        _pl._tokenizer = None                                   # an earlier test injected a fake tokenizer
        try:
            node.encode_and_patch(mdl, FClip(), "a (red hat:1.5) here"); raise SystemExit("weighted prompt without a tokenizer must raise")
        except (ImportError, FileNotFoundError):
            pass

    # ---- real-torch-only checks
    import torch
    if hasattr(torch, "randn"):
        # rope fit keeps fractional positions for integer ids
        ids = torch.zeros(1, 4, 3, dtype=torch.long); ids[0, :, 1] = torch.tensor([0, 100, 200, 255]); ids[0, :, 2] = ids[0, :, 1]
        fitted = lay.make_rope_fit(128)({"img_ids": ids})["img_ids"]
        assert fitted.is_floating_point() and abs(float(fitted[0, 3, 1]) - 255 * 128 / 256) < 1e-4
        # trust region: stats only on request
        a, b = torch.randn(1, 4, 8, 8), torch.randn(1, 4, 8, 8)
        o1, s1 = lay.trust_region(a, b, 0.5, want_stats=False); o2, s2 = lay.trust_region(a, b, 0.5)
        assert torch.allclose(o1, o2) and "rel_mean" not in s1 and "rel_mean" in s2
        # cache key changes when weights are patched in place (LoRA)
        lin = torch.nn.Linear(8, 8)
        k1 = lay.FusionCache().key(lin, torch.ones(1, 2, 3, 4), None, ())
        with torch.no_grad():
            lin.weight.add_(0.5)
        assert k1 != lay.FusionCache().key(lin, torch.ones(1, 2, 3, 4), None, ())
        print("real-torch engine checks passed")


def test_attention_numeric_with_numpy(pkg):
    """Verifies the phrase-weighting maths end to end (image-query/text-key bias, query split, masks, block gating) with a
    numpy stand-in for torch, so it runs without torch.  Skipped when numpy is missing."""
    try:
        import numpy as np
    except ImportError:
        print("numpy missing - attention numeric check skipped")
        return
    from k2pkg import phrase_encoder as pe

    class NT:
        def __init__(self, a): self.a = np.asarray(a)
        shape = property(lambda self: self.a.shape)
        ndim = property(lambda self: self.a.ndim)
        dtype = property(lambda self: self.a.dtype)
        device = "cpu"
        def is_floating_point(self): return np.issubdtype(self.a.dtype, np.floating)
        def __getitem__(self, i): return NT(self.a[i])
        def __setitem__(self, i, v): self.a[i] = v.a if isinstance(v, NT) else v
        def __truediv__(self, o): return NT(self.a / (o.a if isinstance(o, NT) else o))
        def reshape(self, *s): return NT(self.a.reshape(*s))

    class NTorch:
        Tensor = NT
        is_tensor = staticmethod(lambda x: isinstance(x, NT))
        ones = staticmethod(lambda shape, dtype=None, device=None: NT(np.ones(shape, dtype=dtype)))
        zeros = staticmethod(lambda shape, dtype=None, device=None: NT(np.zeros(shape, dtype=dtype)))
        tensor = staticmethod(lambda data, dtype=None, device=None: NT(np.array(data, dtype=dtype)))
        cat = staticmethod(lambda ts, dim=0: NT(np.concatenate([t.a for t in ts], axis=dim)))

    def softmax(x):
        x = x - x.max(-1, keepdims=True); e = np.exp(x); return e / e.sum(-1, keepdims=True)

    def fake_attention(q, k, v, heads, mask=None, skip_reshape=False, skip_output_reshape=False, scale=None, transformer_options=None, **kw):
        qa, ka, va = q.a, k.a, v.a
        logits = np.einsum("bhqd,bhkd->bhqk", qa, ka) * (scale if scale is not None else qa.shape[-1] ** -0.5)
        if mask is not None:
            logits = logits + mask.a
        return NT(softmax(logits) @ va)

    rng = np.random.default_rng(0)
    B, H, T, I, D = 2, 3, 5, 7, 16
    q, k, v = (NT(rng.standard_normal((B, H, T + I, D))) for _ in range(3))
    # one weighted phrase (rows 1-2 at 1.7), one suppressed row (4 at 0), one explicit no-op (0 at 1.0)
    weights = [1.0, 1.7, 1.7, 1.0, 0.0] 
    opts = {"block_index": 3, "block_type": "single", "total_blocks": 28, "img_slice": (T, T + I)}
    call = dict(skip_reshape=True, skip_output_reshape=True, transformer_options=opts)

    def reference(mask=None):
        logits = np.einsum("bhqd,bhkd->bhqk", q.a, k.a) * D ** -0.5
        logits[..., T:, :T] += np.array([0.0 if w == 1.0 else (-80.0 if w == 0.0 else np.log(w)) for w in weights])
        if mask is not None:
            logits = logits + mask
        return softmax(logits) @ v.a

    saved = pe.torch
    pe.torch = NTorch
    try:
        override = pe._make_attention_override(weights, None, 28)
        got = override(fake_attention, q, k, v, H, mask=None, **call)
        assert got.shape == (B, H, T + I, D)
        assert np.allclose(got.a, reference(), atol=1e-9), np.abs(got.a - reference()).max()
        # text queries must be completely untouched by the phrase bias
        plain = fake_attention(q, k, v, H, **call)
        assert np.allclose(got.a[..., :T, :], plain.a[..., :T, :], atol=1e-12)
        assert not np.allclose(got.a[..., T:, :], plain.a[..., T:, :], atol=1e-6)
        # an existing additive attention mask is honoured (query rows are split consistently)
        mask = NT(rng.standard_normal((B, 1, T + I, T + I)) * 0.3)
        got_m = override(fake_attention, q, k, v, H, mask=mask, **call)
        assert np.allclose(got_m.a, reference(mask.a), atol=1e-9)
        # weight 1.0 everywhere is rejected as a patch (nothing to do), and a non-shared block passes through unchanged
        try:
            pe._make_attention_override([1.0, 1.0], None, 28); raise SystemExit("all-ones weights must not install a patch")
        except ValueError:
            pass
        other = dict(call, transformer_options=dict(opts, block_type="double"))
        assert np.allclose(override(fake_attention, q, k, v, H, **other).a, plain.a, atol=1e-12)
        # a wrong token count is reported, never silently mis-weighted
        try:
            pe._make_attention_override([2.0] * (T + 1), None, 28)(fake_attention, q, k, v, H, **call)
            raise SystemExit("mismatched text length must raise")
        except ValueError:
            pass
        # chained overrides: the previous one still runs for blocks this one ignores
        seen = []
        prev = lambda fn, *a, **kw: (seen.append(1), fn(*a, **kw))[1]
        chained = pe._make_attention_override(weights, prev, 28)
        chained(fake_attention, q, k, v, H, **dict(call, transformer_options=dict(opts, block_type="double")))
        assert seen == [1]
    finally:
        pe.torch = saved
    print("attention-weighting maths verified against a numpy reference")


def test_finetuner(pkg):
    """Fine Tuner on a synthetic scene (flat patch, pore-like blobs, hair-like strands, a lip-like colour edge) with known noise.
    Everything is judged RELATIVE to a plain gaussian blur that removes a similar amount of flat-area noise."""
    try:
        import numpy as np
    except ImportError:
        print("numpy missing - fine tuner check skipped")
        return
    from k2pkg import finetuner as ft
    O = ft._Ops(np)
    H = W = 640
    rng = np.random.default_rng(3)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    blur = lambda a, s: ft._blur(O, a, s)
    clean = np.stack([0.78 + 0.04 * np.sin(xx / 200), 0.60 + 0.03 * np.sin(yy / 160), 0.50 + 0 * xx], -1)
    imp = np.zeros((H, W)); n = int(H * W / 3 / 340 / 10)
    imp[rng.integers(0, H, n), rng.integers(0, W // 3, n)] = 1.0
    pores = blur(imp, 1.4); pores = pores / pores.max() * 0.05
    clean[:, :W // 3, 0] -= pores[:, :W // 3]; clean[:, :W // 3, 1] -= 1.1 * pores[:, :W // 3]; clean[:, :W // 3, 2] -= 1.1 * pores[:, :W // 3]
    lips = np.zeros((H, W), bool); lips[300:350, 40:150] = True
    clean[lips] = [0.842, 0.5605, 0.542]                                  # same luma as the skin, different colour
    ph = xx * math.cos(1.2) + yy * math.sin(1.2) + 4 * np.sin(yy / 37.0) + 2 * np.sin(xx / 23.0)
    fr = (ph / 8.0) % 1.0; dist = np.minimum(fr, 1 - fr) * 8.0; strands = np.exp(-dist ** 2 / (2 * 1.3 ** 2))
    mid = slice(W // 3, 2 * W // 3)
    clean[:, mid, :] = np.array([0.36, 0.26, 0.19]) + (np.array([0.12, 0.08, 0.06]) - np.array([0.36, 0.26, 0.19])) * strands[:, mid, None]
    clean[:, 2 * W // 3:, :] = 0.5
    grain = blur(rng.normal(0, 1, (H, W)), 1.0); grain = grain / grain.std() * 0.008
    noisy = np.clip(clean + (rng.normal(0, 0.010, (H, W)) + grain)[..., None] + rng.normal(0, 0.012, (H, W, 3)), 0, 1)
    Yf = lambda a: 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
    R = {"pores": (slice(30, H - 30), slice(30, W // 3 - 30)), "strands": (slice(30, H - 30), slice(W // 3 + 30, 2 * W // 3 - 30)),
         "flat": (slice(30, H - 30), slice(2 * W // 3 + 30, W - 30))}
    cy = Yf(clean)

    def stats(den):
        dy, ny, out = Yf(den), Yf(noisy), {}
        for k, (a, b) in R.items():
            hc, hd = (cy - blur(cy, 2.0))[a, b], (dy - blur(dy, 2.0))[a, b]
            out[k] = (float(np.mean((dy[a, b] - cy[a, b]) ** 2) / np.mean((ny[a, b] - cy[a, b]) ** 2)), float((hd * hc).sum() / (hc * hc).sum()))
        cu, cv = clean[..., 2] - cy, clean[..., 0] - cy
        du, dv = den[..., 2] - dy, den[..., 0] - dy
        a, b = R["flat"]
        out["chroma_noise"] = float(np.std((du - cu)[a, b]) / np.std(((noisy[..., 2] - Yf(noisy)) - cu)[a, b]))
        ring = (blur(lips.astype(float), 3.0) > 0.05) & (blur(lips.astype(float), 3.0) < 0.95)
        out["lip_edge"] = float(np.sqrt(np.mean(((du - cu) ** 2 + (dv - cv) ** 2)[ring])))
        return out

    def run(**kw):
        r, g, b = ft.finetune_planes(O, noisy[..., 0], noisy[..., 1], noisy[..., 2], **kw)
        return np.stack([r, g, b], -1)

    base = stats(noisy)
    out = stats(run())
    ref = stats(np.stack([blur(noisy[..., c], 0.7) for c in range(3)], -1))      # plain blur, similar flat-noise cut
    if os.environ.get("KREA2_TEST_DEBUG"):
        print("DEBUG base", base, "\nDEBUG out", out, "\nDEBUG ref", ref)
    # noise is really removed ...
    assert out["flat"][0] <= 0.50, out["flat"]
    assert out["chroma_noise"] <= 0.42, out["chroma_noise"]
    # ... the strong preset removes at least as much noise as the plain blur manages (within 15%) ...
    strong = stats(run(**ft.PRESETS["clean (strong)"]))
    assert strong["flat"][0] <= ref["flat"][0] * 1.15, (strong["flat"], ref["flat"])
    # ... while hair-strand AND isolated-pore detail is kept far better than by blurring (defaults and strong preset)
    for st, margin in ((out, 0.10), (strong, 0.05)):                   # the strong preset removes as much noise as the blur, so its margin is smaller
        assert st["strands"][1] >= 0.90 and st["strands"][1] >= ref["strands"][1] + 0.08, (st["strands"], ref["strands"])
        assert st["pores"][1] >= ref["pores"][1] + margin, (st["pores"], ref["pores"])
    # a colour edge without a luma edge is not smeared beyond the noise level
    assert out["lip_edge"] <= base["lip_edge"] * 1.25, (out["lip_edge"], base["lip_edge"])
    # strand cleaning lowers the error on strands
    hair0, hair1 = stats(run(hair_clean=0.0)), stats(run(hair_clean=0.5))
    assert hair1["strands"][0] <= hair0["strands"][0] * 0.92, (hair0["strands"], hair1["strands"])
    # exact no-ops, range, small images, manual noise level
    assert np.array_equal(run(strength=0.0), noisy)
    assert run().min() >= 0.0 and run().max() <= 1.0
    tiny = np.random.default_rng(0).random((8, 8, 3))
    assert np.array_equal(np.stack(ft.finetune_planes(O, tiny[..., 0], tiny[..., 1], tiny[..., 2]), -1), tiny)
    strong = stats(run(noise_level=0.04))
    assert strong["flat"][0] < out["flat"][0]
    # a NOISE-FREE textured image must come out essentially unchanged (texture protection / no hallucinated smoothing)
    r, g, b = ft.finetune_planes(O, clean[..., 0], clean[..., 1], clean[..., 2])
    assert float(np.abs(np.stack([r, g, b], -1) - clean).mean()) < 0.003
    # ---- presets: more detail-friendly = less noise removed, more pore detail kept; colour-speckle-only leaves brightness untouched
    gentle, bal = stats(run(**ft.PRESETS["detail first"])), stats(run(**ft.PRESETS["balanced"]))
    assert gentle["flat"][0] > bal["flat"][0] > strong["flat"][0], (gentle["flat"], bal["flat"], strong["flat"])
    assert gentle["pores"][1] >= bal["pores"][1] - 0.01 >= strong["pores"][1] - 0.02, (gentle["pores"], bal["pores"], strong["pores"])
    speck = run(**ft.PRESETS["colour speckle only"])
    assert float(np.abs(Yf(speck) - Yf(noisy)).mean()) < 1e-4 and not np.array_equal(speck, noisy)
    # detail_protect keeps more of the isolated, non-repeating detail at a modest cost in noise removal
    dp0, dp1 = stats(run(detail_protect=0.0)), stats(run(detail_protect=1.0))
    assert dp1["pores"][1] > dp0["pores"][1] + 0.01 and dp1["flat"][0] < 0.65, (dp0["pores"], dp1["pores"], dp1["flat"])
    # backend equivalence (only where real torch exists)
    import torch
    if hasattr(torch, "randn"):
        pt = ft.finetune_planes(ft._Ops(torch), *(torch.from_numpy(noisy[..., c].astype("float32")) for c in range(3)))
        assert max(float(np.abs(pt[c].numpy() - run()[..., c]).max()) for c in range(3)) < 2e-3
        node = ft.Krea2FineTuner()
        img = torch.from_numpy(noisy.astype("float32"))[None]
        o1, rem = node.apply(img)
        assert o1.shape == img.shape and rem.shape[:3] == img.shape[:3] and 0.0 <= float(rem.min()) and float(rem.max()) <= 1.0
        o0, rem0 = node.apply(img, strength=0.0)
        assert torch.equal(o0, img)
    print("fine tuner checks passed (synthetic scene: noise cut x%.2f flat, strand detail %.2f kept vs %.2f for a plain blur)" % (out["flat"][0], out["strands"][1], ref["strands"][1]))


def test_hardening(pkg):
    """Regression tests for failures found by stress-testing: NaN/inf spread, flat backgrounds, HDR values, silent fallback."""
    from k2pkg import _attention_weighting_layout as lay, finetuner as ft
    # ---- wrapper: after the 3rd internal error it must not go silent (reminders at 10, 100, ...)
    wrapper = lay.make_wrapper("k", "T")
    dm = _FakeKrea2DM()
    broken = {"enabled": True, "strength": 0.5, "text_scale": 1.0, "late_floor": 0.0, "taper_start": "abc"}
    lay._STATE.pop("internal_errors", None)
    def ten():
        for _ in range(10):
            _run(wrapper, dm, broken, {"sigmas": 0.5})
    _, printed = captured(ten)
    assert printed.count("INTERNAL ERROR") == 4 and "INTERNAL ERROR #10" in printed, printed.count("INTERNAL ERROR")
    try:
        import numpy as np
    except ImportError:
        print("numpy missing - fine tuner hardening checks skipped"); return
    O = ft._Ops(np)
    rng = np.random.default_rng(5)
    run = lambda img, **kw: np.stack(ft.finetune_planes(O, img[..., 0], img[..., 1], img[..., 2], **kw), -1)
    base = np.clip(0.5 + 0.08 * rng.standard_normal((256, 256, 3)), 0, 1)
    ref = run(base)
    # ---- one NaN pixel / one inf value must not poison the image
    bad = base.copy(); bad[100, 100, :] = np.nan; bad[50, 50, 0] = np.inf
    with np.errstate(all="ignore"):
        out = run(bad)
    assert np.isfinite(out).all() and out.min() >= 0.0 and out.max() <= 1.0
    far = (slice(150, 250), slice(150, 250))
    assert float(np.abs(out[far] - ref[far]).mean()) < 0.01
    # ---- a big perfectly flat background (clipped white studio backdrop) must not switch the cleanup off
    H = W = 512
    yy, xx = np.mgrid[0:H, 0:W]
    clean = np.stack([0.55 + 0.1 * np.sin(xx / 40.0) * np.cos(yy / 55.0), 0.45 + 0.1 * np.cos(xx / 33.0), 0.4 + 0.05 * np.sin(yy / 21.0)], -1)
    cut = int(W * 0.6); clean[:, :cut, :] = 1.0
    noisy = np.clip(clean + rng.normal(0, 0.03, (H, W, 3)) * (np.arange(W)[None, :, None] >= cut), 0, 1)
    Yf = lambda a: 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
    assert ft._estimate_noise(O, Yf(noisy)) > 0.01
    den = run(noisy); sub = (slice(0, H), slice(cut + 20, W - 20))
    assert np.std((Yf(den) - Yf(clean))[sub]) < 0.7 * np.std((Yf(noisy) - Yf(clean))[sub])
    assert np.array_equal(den[:, :cut - 20], noisy[:, :cut - 20]) or float(np.abs(den[:, :cut - 20] - 1.0).max()) < 1e-6   # the flat white part stays white
    # a genuinely noise-free image still reads as noise-free
    assert ft._estimate_noise(O, Yf(clean)) < 0.003
    # ---- HDR / out-of-range values keep their range instead of being flattened to [0, 1]
    hdr = base.copy(); hdr[60:120, 60:120, :] = 2.5; hdr[10:20, 10:20, :] = -0.2
    out = run(hdr)
    assert out.max() > 2.0 and out.min() < -0.1 and float(np.abs(out - hdr).mean()) < 0.1
    print("fine tuner hardening checks passed")


def test_easy(pkg):
    """Krea2T Enhancer (Easy): preset dropdowns win, 'custom' uses the box, bad input never crashes, values stay in range."""
    import shutil, subprocess
    from k2pkg import easy, advanced, _attention_weighting_layout as lay
    N = pkg.NODE_CLASS_MAPPINGS
    assert "Krea2T-Enhancer-Easy" in N and getattr(pkg, "WEB_DIRECTORY", None) == "."
    r = easy.resolve_quick
    assert r("1.5", 0.3, 0.1) == 1.5 and r("custom", 0.37, 0.1) == 0.37 and r("CUSTOM ", 0.37, 0.1) == 0.37
    assert r("banana", 0.2, 0.1) == 0.2 and r(None, 0.2, 0.1) == 0.2 and r("custom", "x", 0.1) == 0.1 and r("custom", float("nan"), 0.1) == 0.1
    assert r(1.25, 9, 0.1) == 1.25 and r("inf", 0.4, 0.1) == 0.4 and r(True, 0.4, 0.1) == 0.4
    it = N["Krea2T-Enhancer-Easy"].INPUT_TYPES()
    assert list(it["required"]) == ["model", "enabled", "strength", "custom_strength", "text_scale", "custom_text_scale", "debug"], list(it["required"])
    for combo, presets in (("strength", easy.STRENGTH_PRESETS), ("text_scale", easy.TEXT_SCALE_PRESETS)):
        values, opts = it["required"][combo]
        assert values == presets + ["custom"] and opts["default"] in values
    lo_s, hi_s = lay.STRENGTH_RANGE; lo_t, hi_t = lay.TEXT_SCALE_RANGE
    assert all(lo_s <= float(v) <= hi_s for v in easy.STRENGTH_PRESETS) and all(lo_t <= float(v) <= hi_t for v in easy.TEXT_SCALE_PRESETS)
    assert set(advanced.Krea2TEnhancerLab.INPUT_TYPES()["optional"]) == set(it["optional"])         # every Lab feature is still there
    node = N["Krea2T-Enhancer-Easy"]()
    cfgof = lambda *a, **k: node.apply(FakeModel(), *a, **k)[0].model_options["transformer_options"][easy.Krea2TEnhancerEasy.KEY]
    c = cfgof(True, "1.5", 0.3, "1.6", 9.9, False)
    assert c["strength"] == 1.5 and c["text_scale"] == 1.6, c                                       # presets win, boxes ignored
    c = cfgof(True, "custom", 0.37, "custom", 2.25, False)
    assert c["strength"] == 0.37 and c["text_scale"] == 2.25, c                                     # custom boxes used
    c = cfgof(True, "custom", 7.0, "custom", 99.0, False)
    assert c["strength"] == 2.0 and c["text_scale"] == 4.0                                           # clamped to the allowed range
    c = cfgof(True, "banana", float("nan"), "banana", float("nan"), False)
    assert c["strength"] == 0.1 and c["text_scale"] == 1.0                                           # never crashes
    c = cfgof(True, "0.5", 1.9, "1.0", 3.0, False, late_floor=1.0, taper_start=0.3, steer_strength=0.0)
    assert c["strength"] == 0.5 and c["late_floor"] == 1.0 and c["taper_start"] == 0.3               # Lab options pass straight through
    # defaults when a workflow stores nothing
    c = cfgof()
    assert c["strength"] == 0.1 and c["text_scale"] == 1.0
    # same family warning logic: Easy followed by Lab is a mix
    lay._STATE.pop("mixed_noted", None)
    m = node.apply(FakeModel())[0]
    _, out = captured(lambda: advanced.Krea2TEnhancerLab().apply(m))
    assert "another Krea2T node family" in out
    # the web extension must at least parse
    if shutil.which("node"):
        res = subprocess.run(["node", "--check", os.path.join(PKG_DIR, "krea2_easy.js")], capture_output=True, text=True)
        assert res.returncode == 0, res.stderr
    print("easy node checks passed")


def test_finetuner_presets_and_colour(pkg):
    """Colour-only detail (freckles, redness) survives the default chroma cleanup; presets, widget order and the JS preset table are consistent."""
    try:
        import numpy as np
    except ImportError:
        print("numpy missing - fine tuner preset checks skipped"); return
    import json, re
    from k2pkg import finetuner as ft
    O = ft._Ops(np)
    # ---- widget order must stay backward compatible: the six old sliders first, new ones only as OPTIONAL inputs
    it = ft.Krea2FineTuner.INPUT_TYPES()
    assert list(it["required"]) == ["image", "strength", "chroma_denoise", "luma_denoise", "texture_protect", "hair_clean", "noise_level"]
    assert list(it["optional"]) == ["preset", "detail_protect"] and it["optional"]["preset"][1]["default"] == "custom"
    assert it["optional"]["preset"][0] == ["custom", *ft.PRESETS]
    for name, p in ft.PRESETS.items():
        assert set(p) == {"chroma_denoise", "luma_denoise", "texture_protect", "hair_clean", "detail_protect"} and all(0.0 <= v <= 1.0 for v in p.values()), name
    base = {"chroma_denoise": 0.9, "luma_denoise": 0.9, "texture_protect": 0.1, "hair_clean": 0.9, "detail_protect": 0.1}
    assert ft.resolve_preset("custom", base) == base and ft.resolve_preset(None, base) == base and ft.resolve_preset("nonsense", base) == base
    assert ft.resolve_preset("BALANCED ", base) == ft.PRESETS["balanced"] and ft.resolve_preset("clean (strong)", base)["luma_denoise"] == 0.55
    # ---- the JS table must equal the Python table, otherwise the sliders would show numbers that are not used
    js = open(os.path.join(PKG_DIR, "krea2_easy.js"), encoding="utf-8").read()
    table = json.loads(re.search(r"const FT_PRESETS = (\{.*?\n\});", js, re.S).group(1))
    assert table == ft.PRESETS, "krea2_easy.js FT_PRESETS differs from PRESETS in finetuner.py"
    assert "FT_SLIDERS" in js and all(f'"{n}"' in js for n in ("preset", "chroma_denoise", "detail_protect"))
    # ---- colour-only detail: freckles with constant brightness on a noisy skin tone
    H = W = 320
    rng = np.random.default_rng(11)
    imp = np.zeros((H, W)); imp[rng.integers(0, H, 600), rng.integers(0, W, 600)] = 1
    fr = ft._blur(O, imp, 1.5); fr = fr / fr.max()
    base_img = np.full((H, W, 3), [0.78, 0.60, 0.50]); Yb = 0.299 * 0.78 + 0.587 * 0.60 + 0.114 * 0.50
    Vb, Ub = 0.78 - Yb, 0.50 - Yb
    Rn, Bn = Yb + Vb + 0.035 * fr, Yb + Ub - 0.02 * fr
    clean = np.stack([Rn, (Yb - 0.299 * Rn - 0.114 * Bn) / 0.587, Bn], -1)
    grain = ft._blur(O, rng.normal(0, 1, (H, W)), 1.0); grain = grain / grain.std() * 0.008
    noisy = np.clip(clean + (rng.normal(0, 0.010, (H, W)) + grain)[..., None] + rng.normal(0, 0.012, (H, W, 3)), 0, 1)
    Yf = lambda a: 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
    def chroma(a): return a[..., 2] - Yf(a), a[..., 0] - Yf(a)
    def kept(den):
        num = den_ = 0.0; mse_d = mse_n = 0.0
        for c, d, n in zip(chroma(clean), chroma(den), chroma(noisy)):
            hf = lambda x: (x - ft._blur(O, x, 2.0))[20:-20, 20:-20]
            num += float((hf(d) * hf(c)).sum()); den_ += float((hf(c) ** 2).sum())
            mse_d += float(np.mean((d - c)[20:-20, 20:-20] ** 2)); mse_n += float(np.mean((n - c)[20:-20, 20:-20] ** 2))
        return num / den_, mse_d / mse_n
    run = lambda **kw: np.stack(ft.finetune_planes(O, noisy[..., 0], noisy[..., 1], noisy[..., 2], **kw), -1)
    k_def, m_def = kept(run())
    k_gen, m_gen = kept(run(**ft.PRESETS["detail first"]))
    k_str, m_str = kept(run(**ft.PRESETS["clean (strong)"]))
    assert k_def >= 0.55 and m_def <= 0.35, (k_def, m_def)           # before 1.9 the default kept only ~0.22 of this detail
    assert k_gen >= k_def >= k_str and m_gen >= m_def >= m_str, ((k_gen, m_gen), (k_def, m_def), (k_str, m_str))
    assert k_str >= 0.45, k_str                                        # even the strong preset no longer erases it
    print("fine tuner preset/colour checks passed (colour detail kept: gentle %.2f, default %.2f, strong %.2f)" % (k_gen, k_def, k_str))


def main():
    pkg = load_pkg()
    from k2pkg import modular, advanced, turbo_sigma_scheduler as sched, _attention_weighting_layout as lay
    N = pkg.NODE_CLASS_MAPPINGS
    assert len(N) == 4 + 4 + 8 + 1 + 1 - 1 or len(N) >= 14, len(N)

    # 1) order independence + isolation of settings
    def chain(order):
        m = FakeModel()
        for step in order:
            m = step(m)
        return m.model_options["transformer_options"][modular.MOD_KEY]
    S = lambda m: N["Krea2T-Strength"]().apply(m, strength=0.2)[0]
    T = lambda m: N["Krea2T-TextScale"]().apply(m, text_scale=1.3)[0]
    F = lambda m: N["Krea2T-Fade"]().apply(m, late_floor=0.1)[0]
    a, b = chain([S, T, F]), chain([F, T, S])
    keys = ("strength", "text_scale", "late_floor", "token_rel_cap", "profile_layout")
    assert all(a[k] == b[k] for k in keys), (a, b)
    assert abs(a["strength"] - 0.2) < 1e-9 and abs(a["text_scale"] - 1.3) < 1e-9 and abs(a["late_floor"] - 0.1) < 1e-9
    only_t = chain([T]); assert only_t["strength"] == 0.0
    only_s = chain([S]); assert only_s["text_scale"] == 1.0
    assert a["profile_layout"] == "original" and len(a["profile"]) == 12

    # 2) gain_profile / profile_layout
    m, out = captured(lambda: N["Krea2T-Strength"]().apply(FakeModel(), 0.2, 0.5, 15.0, False, "per_tap", "1,2,3"))
    cfg = m[0].model_options["transformer_options"][modular.MOD_KEY]
    assert cfg["profile_layout"] == "per_tap" and "ignored" in out and cfg["profile"] == tuple(lay.DEFAULT_PROFILE_12)
    m, _ = captured(lambda: N["Krea2T-Strength"]().apply(FakeModel(), 0.2, 0.5, 15.0, False, "bogus", ",".join(["1"] * 12)))
    cfg = m[0].model_options["transformer_options"][modular.MOD_KEY]
    assert cfg["profile_layout"] == "original" and cfg["profile"] == (1.0,) * 12

    # 3) mixed families warn once, same family never warns
    lay._STATE.pop("mixed_noted", None)
    base = FakeModel()
    old, _ = captured(lambda: N["Krea2T-Enhancer-Lab"]().apply(base))
    _, out = captured(lambda: N["Krea2T-Strength"]().apply(old[0]))
    assert "another Krea2T node family" in out, out
    _, out2 = captured(lambda: N["Krea2T-Strength"]().apply(old[0]))
    assert out2 == "", "must warn only once per combination"
    _, out3 = captured(lambda: N["Krea2T-TextScale"]().apply(S(FakeModel())))
    assert out3 == "", "same family must not warn"

    # 4) scheduler validation: wrong class only warns, wrong shift still raises
    sched._WARNED["class"] = False
    _, out = captured(lambda: sched.validate_turbo_model(FakeModel(cls_name="Krea2X")))
    assert "not 'Krea2'" in out
    try:
        sched.validate_turbo_model(FakeModel(shift=3.0)); raise SystemExit("shift 3.0 must raise")
    except ValueError:
        pass
    sched.validate_turbo_model(FakeModel())
    test_phrase_and_loras(pkg)
    test_engine(pkg)
    test_attention_numeric_with_numpy(pkg)
    test_finetuner(pkg)
    test_finetuner_presets_and_colour(pkg)
    test_hardening(pkg)
    test_easy(pkg)
    print("all pack logic tests passed")


if __name__ == "__main__":
    main()
