"""CPU tests with the pinned LeRobot PI05 code and a one-layer Gemma expert."""
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from torch import nn
from pi05_train.data import rtc_max_delay
from pi05_train.trained_rtc import enable_action_times, prefix_inputs, sample_prefix


def test_delay_range_and_episode_end():
    assert rtc_max_delay({"chunk_size": 50}) == 0
    for bad in (-1, 50, 1.5, True):
        with pytest.raises(ValueError):
            rtc_max_delay({"chunk_size": 50, "rtc_training_max_delay": bad})
    torch.manual_seed(13)
    valid = torch.ones(512, 50, dtype=torch.bool)
    valid[:5, 1:] = False
    prefix = sample_prefix(valid, 9)
    assert not prefix[:5].any()
    assert set(prefix.sum(1).tolist()) == set(range(10))
    assert (prefix[:, 1:] <= prefix[:, :-1]).all()
    assert ((~prefix & valid).sum(1) > 0).all()


def test_fixed_shape_prefix():
    noise = torch.randn(1, 50, 32)
    old = torch.randn(7, 7)
    padded, mask = prefix_inputs(noise, old, 4, 9)
    assert mask.sum() == 4 and not mask[:, 4:].any()
    torch.testing.assert_close(padded[0, :4, :7], old[:4])
    assert not padded[0, :, 7:].any() and not padded[0, 4:].any()
    assert not prefix_inputs(noise, None, 4, 9)[1].any()
    for delay, limit in ((8, 9), (5, 4), (-1, 9), (1, 0)):
        with pytest.raises(ValueError):
            prefix_inputs(noise, old, delay, limit)


def tiny_model():
    from lerobot.policies.pi05.modeling_pi05 import PI05Pytorch, PaliGemmaWithExpertModel
    from transformers.models.gemma.modeling_gemma import GemmaModel, GemmaConfig

    def gemma(adaptive):
        config = GemmaConfig(vocab_size=64, hidden_size=32, intermediate_size=64,
                             num_hidden_layers=1, num_attention_heads=8, head_dim=4,
                             num_key_value_heads=1, use_adarms=adaptive, adarms_cond_dim=32)
        config._attn_implementation = "eager"
        return GemmaModel(config).float()

    model = PI05Pytorch.__new__(PI05Pytorch)
    nn.Module.__init__(model)
    model.config = SimpleNamespace(chunk_size=5, min_period=.004, max_period=4.,
                                   num_inference_steps=3, rtc_config=None, max_action_dim=8)
    model.gradient_checkpointing_enabled = True
    model.rtc_processor = None
    model.sample_time = lambda n, device: torch.full((n,), .6, device=device)
    model.action_in_proj = nn.Linear(8, 32)
    model.action_out_proj = nn.Linear(32, 8)
    model.time_mlp_in = nn.Linear(32, 32)
    model.time_mlp_out = nn.Linear(32, 32)
    backbone = PaliGemmaWithExpertModel.__new__(PaliGemmaWithExpertModel)
    nn.Module.__init__(backbone)
    backbone.freeze_vision_encoder = backbone.train_expert_only = False
    model.paligemma_with_expert = backbone
    backbone.paligemma = nn.Module()
    backbone.paligemma.language_model = gemma(False)
    backbone.paligemma.model = SimpleNamespace(language_model=backbone.paligemma.language_model)
    backbone.paligemma.config = SimpleNamespace(text_config=backbone.paligemma.language_model.config)
    backbone.gemma_expert = nn.Module()
    backbone.gemma_expert.model = gemma(True)
    backbone.gemma_expert.model.gradient_checkpointing = True
    for layer in backbone.gemma_expert.modules():
        if getattr(layer, "dense", None) is not None:
            nn.init.normal_(layer.dense.weight, std=.1)
    return model


def test_real_pi05_forward_backward_and_eager_inference(monkeypatch):
    from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
    from pi05_train import trained_rtc
    from pi05_train.model import flow_loss

    torch.manual_seed(7)
    model = tiny_model()
    tokens = torch.tensor([[2, 3, 0], [4, 5, 6]])
    actions = torch.randn(2, 5, 8)
    inputs = ([], [], tokens, tokens != 0, actions)
    torch.manual_seed(99)
    reference = model(*inputs)
    keys = list(model.state_dict())
    enable_action_times(model)
    assert keys == list(model.state_dict())
    torch.manual_seed(99)
    loss = trained_rtc.conditioned_losses(model, *inputs, torch.zeros(2, 5, dtype=torch.bool))
    torch.testing.assert_close(loss, reference)
    policy = SimpleNamespace(model=model, rtc_training_max_delay=3, _preprocess_images=lambda _: ([], []),
                             prepare_action=lambda _: actions)
    batch = {OBS_LANGUAGE_TOKENS: tokens, OBS_LANGUAGE_ATTENTION_MASK: tokens != 0,
             "action_is_pad": torch.tensor([[0, 0, 0, 0, 1], [0, 0, 0, 0, 0]])}
    prefix = torch.arange(5)[None] < torch.tensor([[2], [3]])
    monkeypatch.setattr(trained_rtc, "sample_prefix", lambda valid, limit: prefix)
    seen = []
    hook = model.action_in_proj.register_forward_pre_hook(lambda _, args: seen.append(args[0].detach()))
    loss, numerator, count = flow_loss(policy, batch)
    hook.remove()
    torch.testing.assert_close(seen[0][prefix], actions[prefix])
    assert count == 4 and torch.isclose(loss * 4, numerator)
    loss.backward()
    for layer in (model.time_mlp_in, model.action_in_proj, model.action_out_proj):
        assert torch.isfinite(layer.weight.grad).all() and layer.weight.grad.abs().sum() > 0

    model.eval()
    batch = {key: value[:1] for key, value in batch.items()}
    noise = torch.randn(1, 5, 8)
    old = torch.randn(4, 7)
    plain = trained_rtc.predict_trained(policy, batch, noise)
    expected = model.sample_actions([], [], tokens[:1], tokens[:1] != 0, noise=noise)
    torch.testing.assert_close(plain, expected[:, :, :7])
    result = trained_rtc.predict_trained(policy, batch, noise, old, 2)
    assert torch.equal(result[0, :2], old[:2])
    assert not torch.equal(result[:, 2:], plain[:, 2:])
    changed = old.clone()
    changed[2:] += 100
    torch.testing.assert_close(result, trained_rtc.predict_trained(policy, batch, noise, changed, 2))


def test_graph_forward_updates_mask_and_cached_conditions():
    """Run the graph's actual PI05 body on CPU without CUDA capture."""
    from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
    from pi05_train.trained_rtc import predict_trained
    from piper_pi05.cuda_graph import CudaGraphActionPredictor
    from piper_pi05.graph_simplify import CachedProjection

    torch.manual_seed(3)
    policy = nn.Module()
    policy.model = tiny_model()
    enable_action_times(policy.model)
    policy.rtc_training_max_delay = 3
    policy.config = policy.model.config
    policy._preprocess_images = lambda _: ([], [])
    policy.eval().requires_grad_(False)
    batch = {OBS_LANGUAGE_TOKENS: torch.tensor([[1, 3, 4]]),
             OBS_LANGUAGE_ATTENTION_MASK: torch.ones(1, 3, dtype=torch.bool)}
    noise = torch.randn(1, 5, 8)
    old = torch.randn(4, 7)
    runner = CudaGraphActionPredictor(policy, trained=True)
    runner.static = dict(batch, __noise=noise)
    runner._prepare_pi05()
    expected = [predict_trained(policy, batch, noise, old, d) for d in range(4)]
    expert = policy.model.paligemma_with_expert.gemma_expert.model
    for norm in (expert.layers[0].input_layernorm, expert.layers[0].post_attention_layernorm, expert.norm):
        conditions = runner.time_conditions
        norm.dense = CachedProjection(conditions, [norm.dense(c) for c in conditions])
    for d in (0, 2, 3, 1, 0):
        runner.static["__rtc_prefix"], runner.static["__rtc_mask"] = prefix_inputs(noise, old, d, 3)
        torch.testing.assert_close(runner._forward(), expected[d])


def test_trained_norm_selects_clean_and_noisy_gates():
    from transformers.models.gemma.modeling_gemma import GemmaRMSNorm
    from pi05_train.trained_rtc import ActionRMSNorm
    norm = GemmaRMSNorm(8, cond_dim=8).float()
    nn.init.normal_(norm.dense.weight)
    x, clean, noisy = torch.randn(2, 5, 8), torch.randn(1, 8), torch.randn(2, 8)
    prefix = (torch.arange(5)[None] < torch.tensor([[1], [4]])).unsqueeze(-1)
    trained = ActionRMSNorm(norm)
    actual = trained(x, (noisy, clean, prefix))
    for result, left, right in zip(actual, norm(x, clean), norm(x, noisy)):
        torch.testing.assert_close(result, torch.where(prefix, left, right))


def test_initialize_from_ordinary_checkpoint(tmp_path):
    import json
    from safetensors.torch import save_file
    from pi05_train.model import initialize_weights

    tokenizer = tmp_path / "tokenizer.model"
    tokenizer.write_bytes(b"test")
    cfg = {"model": {"tokenizer_file": str(tokenizer), "weights_sha256": "test",
                     "max_action_dim": 32, "max_state_dim": 32, "chunk_size": 50},
           "dataset": {"image_keys": ["rgb"], "action_representation": "joint_absolute", "fps": 10},
           "lora": {"rank": 16}}
    (tmp_path / "experiment.json").write_text(json.dumps(cfg))
    source = nn.Linear(3, 2)
    target = nn.Linear(3, 2)
    save_file(source.state_dict(), str(tmp_path / "trainable.safetensors"))
    cfg["model"]["rtc_training_max_delay"] = 9
    initialize_weights(target, cfg, tmp_path)
    torch.testing.assert_close(target.weight, source.weight)
    cfg["dataset"]["fps"] = 25
    with pytest.raises(ValueError, match="dataset.fps"):
        initialize_weights(target, cfg, tmp_path)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA graph capture")
def test_trained_cuda_graph_replay():
    from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
    from pi05_train.trained_rtc import predict_trained
    from piper_pi05.cuda_graph import CudaGraphActionPredictor

    policy = nn.Module()
    policy.model = tiny_model()
    enable_action_times(policy.model)
    policy.rtc_training_max_delay = 3
    policy.config = policy.model.config
    policy.config.image_features = {"image": None}
    policy._preprocess_images = lambda _: ([], [])
    policy.cuda().eval().requires_grad_(False)
    runner = CudaGraphActionPredictor(policy, trained=True)
    batch = {OBS_LANGUAGE_TOKENS: torch.tensor([[1, 3, 4]], device="cuda"),
             OBS_LANGUAGE_ATTENTION_MASK: torch.ones(1, 3, device="cuda", dtype=torch.bool),
             "image": torch.zeros(1, device="cuda")}
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for d in (None, 2, 3, 0, 1, None):
            noise = torch.randn(1, 5, 8, device="cuda")
            old = None if d is None else torch.randn(4, 7, device="cuda")
            expected = predict_trained(policy, batch, noise, old, d or 0)
            actual = runner(batch, noise=noise, prev_chunk_left_over=old, inference_delay=d or 0)
            torch.testing.assert_close(actual, expected)
