"""Explicit Gaussian latent actions and Bernoulli stopping for HuggingFace multimodal models.

The base multimodal language model is unmodified. A temporary embedding hook replaces
only the recorded latent marker inputs, preserving native image processing and rotary
positions. Every policy-gradient replay conditions on the saved latent actions rather
than regenerating latents. Stop/continue decisions follow the two-class softmax over
the `<latent>` and `</latent_end>` token logits.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, fields
import inspect
import math
from typing import Any

import torch
from torch import Tensor, nn
import torch.nn.functional as F


@dataclass(frozen=True)
class LatentPolicyConfig:
    latent_start_id: int
    latent_token_id: int
    latent_end_id: int
    eos_token_id: int
    pad_token_id: int
    sigma: float = 0.5
    min_latent_steps: int = 1
    max_latent_steps: int = 8
    max_answer_tokens: int = 128
    temperature: float = 1.0
    stop_temperature: float = 1.0
    use_cache: bool = True
    replay_mode: str = "sequential"
    continue_logit_bias: float = 0.0
    answer_prefix_ids: tuple[int, ...] = ()

    def __post_init__(self):
        if not math.isfinite(self.sigma) or self.sigma <= 0:
            raise ValueError("sigma must be finite and strictly positive")
        if not math.isfinite(self.continue_logit_bias):
            raise ValueError("continue_logit_bias must be finite")
        if not 0 <= self.min_latent_steps <= self.max_latent_steps:
            raise ValueError("require 0 <= min_latent_steps <= max_latent_steps")
        if self.max_latent_steps < 0 or self.max_answer_tokens < 1:
            raise ValueError("latent budget must be >= 0 and answer budget must be >= 1")
        if self.temperature <= 0 or self.stop_temperature <= 0:
            raise ValueError("sampling temperatures must be positive")
        if len({self.latent_start_id, self.latent_token_id, self.latent_end_id}) != 3:
            raise ValueError("latent start/continue/end token IDs must be distinct")
        if self.replay_mode not in ("sequential", "full"):
            raise ValueError("replay_mode must be 'sequential' or 'full'")
        if self.replay_mode == "sequential" and not self.use_cache:
            raise ValueError("Sequential replay requires cached rollout (use_cache=True)")


@dataclass
class TrajectoryScores:
    latent_logps: Tensor
    latent_means: Tensor
    stop_logps: Tensor
    stop_probs: Tensor  # [S, 2], columns continue=0, stop=1
    answer_logps: Tensor
    answer_logits: Tensor | None = None  # [T, V], temperature-scaled

    def detached_cpu(self, *, keep_answer_logits: bool = False):
        return TrajectoryScores(**{
            f.name: (
                None if f.name == "answer_logits" and not keep_answer_logits
                else getattr(self, f.name).detach().cpu().clone()
                if isinstance(getattr(self, f.name), Tensor)
                else getattr(self, f.name)
            ) for f in fields(self)
        })


def _cpu_tree(value):
    if isinstance(value, Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: _cpu_tree(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_cpu_tree(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_cpu_tree(v) for v in value)
    return value


def _device_tree(value, device):
    if isinstance(value, Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {k: _device_tree(v, device) for k, v in value.items()}
    if isinstance(value, list):
        return [_device_tree(v, device) for v in value]
    if isinstance(value, tuple):
        return tuple(_device_tree(v, device) for v in value)
    return value


@dataclass
class LatentTrajectory:
    prompt_inputs: dict[str, Any]
    input_ids: Tensor
    attention_mask: Tensor
    prompt_length: int
    context_length: int
    latent_positions: Tensor
    latent_actions: Tensor
    stop_positions: Tensor
    stop_actions: Tensor
    answer_positions: Tensor
    answer_ids: Tensor
    old_scores: TrajectoryScores
    latent_termination_reason: str
    termination_reason: str
    deterministic: bool

    @property
    def latent_steps(self) -> int:
        return int(self.latent_positions.numel())

    @property
    def completion_ids(self) -> Tensor:
        return self.input_ids[0, self.prompt_length:]


def gaussian_log_prob(actions: Tensor, means: Tensor, sigma: float) -> Tensor:
    """Full-dimensional isotropic Gaussian log density."""
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    residual = (actions.float() - means.float()) / sigma
    return -0.5 * residual.square().sum(-1) - actions.shape[-1] * math.log(sigma * math.sqrt(2 * math.pi))


def gaussian_kl(means: Tensor, reference_means: Tensor, sigma: float) -> Tensor:
    """Exact KL divergence KL(N(mu, sigma^2 I) || N(mu_ref, sigma^2 I)) per latent step."""
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    return (means.float() - reference_means.float()).square().sum(-1) / (2 * sigma * sigma)


def categorical_kl(logits: Tensor, reference_logits: Tensor) -> Tensor:
    """Exact categorical KL divergence per token decision."""
    logp = F.log_softmax(logits.float(), dim=-1)
    logq = F.log_softmax(reference_logits.float(), dim=-1)
    return (logp.exp() * (logp - logq)).sum(-1)


def bernoulli_kl(probs: Tensor, reference_probs: Tensor) -> Tensor:
    """Exact KL divergence for binary [continue, stop] distributions."""
    p = probs.float()
    q = reference_probs.float()
    tiny = torch.finfo(torch.float32).tiny
    return (p * (p.clamp_min(tiny).log() - q.clamp_min(tiny).log())).sum(-1)


@contextmanager
def _eval_mode(model):
    prior = model.training
    model.eval()
    try:
        yield
    finally:
        model.train(prior)


@contextmanager
def _isolated_probe_state(model):
    """Save and restore rotary position state and training mode around a sufficiency probe."""
    position_names = (
        "rope_deltas", "rope_delta", "_rope_deltas", "cache_position",
        "_cache_position", "position_ids", "max_seq_len_cached",
        "inv_freq", "attention_scaling",
    )
    modules = list(model.modules())
    modes = [(module, module.training) for module in modules]
    saved = []
    for module in modules:
        for name in position_names:
            owned = name in module.__dict__ or name in module._buffers
            value = getattr(module, name) if owned else None
            if owned and value is not None and not isinstance(value, (Tensor, int, float, bool)):
                raise TypeError(f"Unsupported mutable position state: {type(module).__name__}.{name}")
            snapshot = value.detach().clone() if isinstance(value, Tensor) else value
            saved.append((module, name, owned, value, snapshot))
    model.eval()
    try:
        yield
    finally:
        for module, name, owned, original, snapshot in saved:
            if owned:
                if isinstance(original, Tensor):
                    if original.shape != snapshot.shape:
                        original.resize_as_(snapshot)
                    original.copy_(snapshot)
                setattr(module, name, original)
            elif name in module.__dict__ or name in module._buffers:
                delattr(module, name)
        for module, was_training in modes:
            module.training = was_training


class LatentActor(nn.Module):
    def __init__(self, model: nn.Module, config: LatentPolicyConfig):
        super().__init__()
        self.model = model
        self.policy_config = config

    @property
    def device(self):
        return self.model.get_input_embeddings().weight.device

    def _forward_model(self, inputs, *, latent_positions=None, latent_actions=None, logits_to_keep=0):
        """Capture final hidden states at lm_head input and optionally inject continuous latent vectors."""
        captured = []
        replacements = []
        ids = inputs["input_ids"]
        embedding = self.model.get_input_embeddings()
        lm_head = self.model.get_output_embeddings()
        if lm_head is None:
            raise ValueError("The HuggingFace model must expose get_output_embeddings()")

        def replace_embeddings(module, args, output):
            if latent_positions is None or latent_positions.numel() == 0:
                return output
            if not args or args[0].shape != ids.shape or output.ndim != 3:
                return output
            if not torch.equal(args[0], ids):
                return output
            replacement = output.clone()
            replacement[0, latent_positions.to(output.device)] = latent_actions.to(
                device=output.device, dtype=output.dtype
            )
            replacements.append(True)
            return replacement

        def capture_hidden(module, args):
            captured.append(args[0])

        embed_handle = embedding.register_forward_hook(replace_embeddings)
        head_handle = lm_head.register_forward_pre_hook(capture_hidden)
        kwargs = dict(inputs)
        kwargs.update(return_dict=True, output_hidden_states=False, logits_to_keep=logits_to_keep)
        try:
            result = self.model(**kwargs)
        finally:
            embed_handle.remove()
            head_handle.remove()
        if len(captured) != 1:
            raise RuntimeError(f"Expected one LM-head call, observed {len(captured)}")
        if latent_positions is not None and latent_positions.numel() and len(replacements) != 1:
            raise RuntimeError(f"Expected one latent embedding injection, observed {len(replacements)}")
        hidden = captured[0]
        if hidden.ndim != 3 or result.logits.ndim != 3:
            raise RuntimeError("Expected batched [B, T, H] states and [B, T, V] logits")
        return result.logits, hidden, getattr(result, "past_key_values", None)

    @staticmethod
    def _complete_inputs(prompt_inputs, input_ids, attention_mask):
        result = dict(prompt_inputs)
        original_len = result["input_ids"].shape[1]
        result["input_ids"] = input_ids
        result["attention_mask"] = attention_mask
        for key in ("token_type_ids", "mm_token_type_ids"):
            if key in result and isinstance(result[key], Tensor):
                value = result[key]
                if value.ndim == 2 and value.shape[1] == original_len:
                    extra = input_ids.shape[1] - original_len
                    result[key] = torch.cat((value, value.new_zeros((1, extra))), dim=1)
        for key in ("position_ids", "cache_position", "past_key_values"):
            result.pop(key, None)
        return result

    def _initial_context(self, model_inputs):
        get_base = getattr(self.model, "get_base_model", None)
        base = get_base() if callable(get_base) else self.model
        if hasattr(base, "model") and hasattr(base.model, "rope_deltas"):
            base.model.rope_deltas = None
        if hasattr(base, "rope_deltas"):
            base.rope_deltas = None
        inputs = _device_tree(dict(model_inputs), self.device)
        ids = inputs["input_ids"]
        if ids.ndim != 2 or ids.shape[0] != 1:
            raise ValueError("rollout expects one image/question per call (batch size 1)")
        mask = inputs.get("attention_mask", torch.ones_like(ids))
        if not bool(mask.all()):
            raise ValueError("Pass an unpadded single prompt; trim padding before rollout")
        prompt_length = ids.shape[1]
        if int(ids[0, -1]) != self.policy_config.latent_start_id:
            ids = torch.cat((ids, ids.new_tensor([[self.policy_config.latent_start_id]])), dim=1)
            mask = torch.cat((mask, mask.new_ones((1, 1))), dim=1)
        return inputs, ids, mask, prompt_length

    def _cached_model_inputs(self, original, ids, mask, cache):
        """Construct single-token cached inputs using native multimodal rotary helpers."""
        get_base = getattr(self.model, "get_base_model", None)
        base = get_base() if callable(get_base) else self.model
        prepare_positions = getattr(base, "_prepare_position_ids_for_generation", None)
        prepare_inputs = getattr(base, "prepare_inputs_for_generation", None)
        position = ids.shape[1] - 1
        if callable(prepare_positions) and callable(prepare_inputs):
            kwargs = self._complete_inputs(original, ids, mask)
            for key in ("input_ids", "inputs_embeds", "position_ids", "cache_position", "past_key_values"):
                kwargs.pop(key, None)
            kwargs.update(
                attention_mask=mask,
                past_key_values=cache,
                use_cache=True,
                cache_position=torch.tensor([position], device=ids.device),
            )
            kwargs["position_ids"] = prepare_positions(ids, kwargs)
            has_next_seq = any(
                "next_sequence_length" in inspect.signature(cls.prepare_inputs_for_generation).parameters
                for cls in type(base).__mro__
                if hasattr(cls, "prepare_inputs_for_generation")
            )
            extra_kw = {"next_sequence_length": 1} if has_next_seq else {}
            prepared = prepare_inputs(ids, is_first_iteration=False, **extra_kw, **kwargs)
            query_length = prepared["input_ids"].shape[1]
            positions = prepared.get("position_ids")
            if positions is not None and positions.ndim == 3 and positions.shape[0] == 1:
                positions = positions.expand(4, -1, -1).contiguous()
                prepared["position_ids"] = positions
            if query_length != 1 or positions is None or positions.shape[-1] != query_length:
                raise RuntimeError(
                    f"Cached preparation mismatch: qlen={query_length}, "
                    f"pos={None if positions is None else tuple(positions.shape)}"
                )
            for key in ("token_type_ids", "mm_token_type_ids"):
                if key in prepared and isinstance(prepared[key], Tensor):
                    prepared[key] = prepared[key][..., -query_length:]
            return prepared

        if original.get("image_grid_thw") is not None or original.get("video_grid_thw") is not None:
            raise ValueError("Cached multimodal rollout requires native generation position helpers")
        return {
            "input_ids": ids[:, -1:],
            "attention_mask": mask,
            "past_key_values": cache,
            "use_cache": True,
            "cache_position": torch.tensor([position], device=ids.device),
            "position_ids": (mask.long().cumsum(-1) - 1)[:, -1:],
        }

    @torch.no_grad()
    def rollout(self, model_inputs, num_generations=1, *, deterministic=False, generator=None):
        """Sample G trajectories for a single prompt."""
        if num_generations < 1:
            raise ValueError("num_generations must be positive")
        with _eval_mode(self.model):
            return [
                self._rollout_one(model_inputs, deterministic, generator)
                for _ in range(num_generations)
            ]

    @torch.no_grad()
    def probe_prefix_options(
        self,
        trajectory: LatentTrajectory,
        choice_token_ids: dict[str, tuple[int, ...]],
    ) -> list[dict[str, float]]:
        """Evaluate normalized option probabilities at each latent prefix 1..K."""
        cfg = self.policy_config
        if not isinstance(choice_token_ids, dict) or len(choice_token_ids) < 2:
            raise ValueError("Supply at least two canonical option labels")
        labels, token_ids = [], []
        for label, pieces in choice_token_ids.items():
            if not isinstance(label, str) or not label.strip():
                raise ValueError("Canonical option labels must be nonempty strings")
            if not isinstance(pieces, (tuple, list)) or len(pieces) != 1:
                raise ValueError("Sufficiency probes require exactly one token per canonical label")
            token_id = pieces[0]
            if type(token_id) is not int or token_id < 0:
                raise ValueError("Canonical option token IDs must be nonnegative integers")
            labels.append(label)
            token_ids.append(token_id)
        if len(set(token_ids)) != len(token_ids):
            raise ValueError("Canonical option labels must have distinct token IDs")
        if not cfg.use_cache:
            raise ValueError("Sufficiency probes require use_cache=True for sequential replay")
        if trajectory.latent_actions.ndim != 2 or trajectory.latent_positions.ndim != 1:
            raise ValueError("Malformed saved latent actions or positions")
        count = trajectory.latent_actions.shape[0]
        if trajectory.latent_positions.numel() != count or count > cfg.max_latent_steps:
            raise ValueError("Saved latent action count does not match the trajectory")
        expected_positions = torch.arange(
            trajectory.context_length,
            trajectory.context_length + count,
            device=trajectory.latent_positions.device,
        )
        if not torch.equal(trajectory.latent_positions, expected_positions):
            raise ValueError("Probe expects consecutive saved latent action positions")
        head = self.model.get_output_embeddings()
        vocab_size = int(head.weight.shape[0])
        if max(token_ids) >= vocab_size:
            raise ValueError("Canonical option token ID is outside the model vocabulary")
        results = []
        for prefix_length in range(1, count + 1):
            with _isolated_probe_state(self.model):
                original, ids, mask, _ = self._initial_context(trajectory.prompt_inputs)
                if ids.shape[1] != trajectory.context_length:
                    raise ValueError("Saved prompt and latent context boundary disagree")
                initial = self._complete_inputs(original, ids, mask)
                initial["use_cache"] = True
                logits, _, cache = self._forward_model(initial, logits_to_keep=1)
                last_logits = logits[0, -1].float()
                if cache is None:
                    raise RuntimeError("Model did not return a fresh probe KV cache")

                def append(token_id, action=None):
                    nonlocal ids, mask, cache, last_logits
                    ids = torch.cat((ids, ids.new_tensor([[token_id]])), dim=1)
                    mask = torch.cat((mask, mask.new_ones((1, 1))), dim=1)
                    inputs = self._cached_model_inputs(original, ids, mask, cache)
                    positions = ids.new_tensor([0]) if action is not None else None
                    actions = action.to(self.device).unsqueeze(0) if action is not None else None
                    logits, _, cache = self._forward_model(
                        inputs,
                        latent_positions=positions,
                        latent_actions=actions,
                        logits_to_keep=1,
                    )
                    last_logits = logits[0, -1].float()
                    if cache is None:
                        raise RuntimeError("Model discarded the probe KV cache during sequential replay")

                for index in range(prefix_length):
                    append(cfg.latent_token_id, trajectory.latent_actions[index])
                append(cfg.latent_end_id)
                for token_id in cfg.answer_prefix_ids:
                    append(int(token_id))
                option_logits = last_logits[token_ids]
                if not torch.isfinite(option_logits).all():
                    raise FloatingPointError("Nonfinite option logits in sufficiency probe")
                probabilities = F.softmax(option_logits, dim=-1).detach().cpu().tolist()
                results.append(dict(zip(labels, probabilities)))
                del initial, original, ids, mask, cache, logits, last_logits
        return results

    def _rollout_one(self, model_inputs, deterministic, generator):
        cfg = self.policy_config
        original, ids, mask, prompt_length = self._initial_context(model_inputs)
        context_length = ids.shape[1]
        latent_positions, actions, means, latent_logps = [], [], [], []
        stop_positions, stop_actions, stop_logps, stop_probs = [], [], [], []
        answer_positions, answer_ids, answer_logps = [], [], []
        initial = self._complete_inputs(original, ids, mask)
        initial["use_cache"] = cfg.use_cache
        logits, hidden, cache = self._forward_model(initial, logits_to_keep=1)
        last_logits, last_hidden = logits[0, -1].float(), hidden[0, -1]

        def append_and_forward(token_id, action=None):
            nonlocal ids, mask, cache, last_logits, last_hidden
            ids = torch.cat((ids, ids.new_tensor([[token_id]])), dim=1)
            mask = torch.cat((mask, mask.new_ones((1, 1))), dim=1)
            if cfg.use_cache and cache is not None:
                step_inputs = self._cached_model_inputs(original, ids, mask, cache)
                positions = ids.new_tensor([0]) if action is not None else None
                step_actions = action.unsqueeze(0) if action is not None else None
            else:
                step_inputs = self._complete_inputs(original, ids, mask)
                step_inputs["use_cache"] = False
                positions = ids.new_tensor(latent_positions)
                step_actions = torch.stack(actions) if actions else None
            logits, hidden, cache = self._forward_model(
                step_inputs,
                latent_positions=positions,
                latent_actions=step_actions,
                logits_to_keep=1,
            )
            last_logits, last_hidden = logits[0, -1].float(), hidden[0, -1]

        latent_reason = "fixed_zero_latent" if cfg.max_latent_steps == 0 else "max_latent_steps"
        while len(actions) < cfg.max_latent_steps:
            if len(actions) >= cfg.min_latent_steps:
                binary_logits = last_logits[[cfg.latent_token_id, cfg.latent_end_id]] / cfg.stop_temperature
                if cfg.continue_logit_bias != 0.0 and len(actions) < 3:
                    binary_logits = binary_logits.clone()
                    binary_logits[0] = binary_logits[0] + float(cfg.continue_logit_bias)
                binary_logps = F.log_softmax(binary_logits, dim=-1)
                decision = (
                    int(binary_logits.argmax())
                    if deterministic
                    else int(torch.multinomial(binary_logps.exp(), 1, generator=generator))
                )
                stop_positions.append(ids.shape[1] - 1)
                stop_actions.append(decision)
                stop_logps.append(binary_logps[decision])
                stop_probs.append(binary_logps.exp())
                if decision == 1:
                    latent_reason = "deterministic_stop" if deterministic else "sampled_stop"
                    break
            mean = last_hidden.float()
            action = (
                mean
                if deterministic
                else mean + cfg.sigma * torch.randn(
                    mean.shape, device=mean.device, dtype=torch.float32, generator=generator
                )
            )
            latent_positions.append(ids.shape[1])
            actions.append(action)
            means.append(mean)
            latent_logps.append(gaussian_log_prob(action, mean, cfg.sigma))
            append_and_forward(cfg.latent_token_id, action)

        append_and_forward(cfg.latent_end_id)
        for prefix_token in cfg.answer_prefix_ids:
            append_and_forward(int(prefix_token))

        answer_reason = "answer_budget"
        for answer_index in range(cfg.max_answer_tokens):
            answer_logits = last_logits / cfg.temperature
            logps = F.log_softmax(answer_logits, dim=-1)
            token = (
                int(answer_logits.argmax())
                if deterministic
                else int(torch.multinomial(logps.exp(), 1, generator=generator))
            )
            answer_positions.append(ids.shape[1])
            answer_ids.append(token)
            answer_logps.append(logps[token])
            if token == cfg.eos_token_id:
                ids = torch.cat((ids, ids.new_tensor([[token]])), dim=1)
                mask = torch.cat((mask, mask.new_ones((1, 1))), dim=1)
                answer_reason = "eos"
                break
            if answer_index + 1 == cfg.max_answer_tokens:
                ids = torch.cat((ids, ids.new_tensor([[token]])), dim=1)
                mask = torch.cat((mask, mask.new_ones((1, 1))), dim=1)
            else:
                append_and_forward(token)

        hdim = last_hidden.shape[-1]
        empty = last_hidden.new_empty((0,), dtype=torch.float32)
        old = TrajectoryScores(
            torch.stack(latent_logps) if latent_logps else empty,
            torch.stack(means) if means else empty.reshape(0, 1).expand(0, hdim),
            torch.stack(stop_logps) if stop_logps else empty,
            torch.stack(stop_probs) if stop_probs else empty.reshape(0, 1).expand(0, 2),
            torch.stack(answer_logps),
            None,
        ).detached_cpu()
        return LatentTrajectory(
            prompt_inputs=_cpu_tree(original),
            input_ids=ids.detach().cpu(),
            attention_mask=mask.detach().cpu(),
            prompt_length=prompt_length,
            context_length=context_length,
            latent_positions=torch.tensor(latent_positions, dtype=torch.long),
            latent_actions=(torch.stack(actions).detach().cpu() if actions else torch.empty((0, hdim))),
            stop_positions=torch.tensor(stop_positions, dtype=torch.long),
            stop_actions=torch.tensor(stop_actions, dtype=torch.long),
            answer_positions=torch.tensor(answer_positions, dtype=torch.long),
            answer_ids=torch.tensor(answer_ids, dtype=torch.long),
            old_scores=old,
            latent_termination_reason=latent_reason,
            termination_reason=answer_reason,
            deterministic=deterministic,
        )

    def forward(self, trajectory: LatentTrajectory) -> TrajectoryScores:
        return self.score(trajectory)

    def score(self, trajectory: LatentTrajectory) -> TrajectoryScores:
        if self.policy_config.replay_mode == "sequential":
            return self.score_sequential(trajectory)
        return self.score_full(trajectory)

    def score_sequential(self, trajectory: LatentTrajectory) -> TrajectoryScores:
        """Replay rollout prefill and one-token cached forwards while retaining autograd graph."""
        if getattr(self.model, "is_gradient_checkpointing", False):
            raise ValueError("Sequential cached replay requires gradient_checkpointing_disable()")
        cfg, device = self.policy_config, self.device
        original = _device_tree(trajectory.prompt_inputs, device)
        full_ids = trajectory.input_ids.to(device)
        full_mask = trajectory.attention_mask.to(device)
        actions = trajectory.latent_actions.to(device)
        latent_at = {int(position) - 1: i for i, position in enumerate(trajectory.latent_positions.tolist())}
        latent_input_at = {int(position): i for i, position in enumerate(trajectory.latent_positions.tolist())}
        stop_at = {int(position): i for i, position in enumerate(trajectory.stop_positions.tolist())}
        answer_at = {int(position) - 1: i for i, position in enumerate(trajectory.answer_positions.tolist())}
        latent_logps, latent_means, stop_logps, stop_probs = [], [], [], []
        answer_logps, answer_logits = [], []
        ids = full_ids[:, :trajectory.context_length].contiguous()
        mask = full_mask[:, :trajectory.context_length].contiguous()
        initial = self._complete_inputs(original, ids, mask)
        initial["use_cache"] = True
        with _eval_mode(self.model):
            logits, hidden, cache = self._forward_model(initial, logits_to_keep=1)
            if cache is None:
                raise RuntimeError("Sequential replay requires a differentiable KV cache")
            for prediction_pos in range(trajectory.context_length - 1, full_ids.shape[1] - 1):
                last_logits, last_hidden = logits[0, -1].float(), hidden[0, -1].float()
                if prediction_pos in latent_at:
                    index = latent_at[prediction_pos]
                    latent_means.append(last_hidden)
                    latent_logps.append(gaussian_log_prob(actions[index], last_hidden, cfg.sigma))
                if prediction_pos in stop_at:
                    index = stop_at[prediction_pos]
                    binary_logits = last_logits[[cfg.latent_token_id, cfg.latent_end_id]] / cfg.stop_temperature
                    if cfg.continue_logit_bias != 0.0 and (index + cfg.min_latent_steps) < 3:
                        binary_logits = binary_logits.clone()
                        binary_logits[0] = binary_logits[0] + float(cfg.continue_logit_bias)
                    binary_logps = F.log_softmax(binary_logits, dim=-1)
                    decision = int(trajectory.stop_actions[index])
                    stop_logps.append(binary_logps[decision])
                    stop_probs.append(binary_logps.exp())
                if prediction_pos in answer_at:
                    index = answer_at[prediction_pos]
                    scaled = last_logits / cfg.temperature
                    answer_logits.append(scaled)
                    answer_logps.append(F.log_softmax(scaled, dim=-1)[int(trajectory.answer_ids[index])])
                next_pos = prediction_pos + 1
                if next_pos == full_ids.shape[1] - 1:
                    break
                ids = full_ids[:, :next_pos + 1].contiguous()
                mask = full_mask[:, :next_pos + 1].contiguous()
                step_inputs = self._cached_model_inputs(original, ids, mask, cache)
                action_index = latent_input_at.get(next_pos)
                inject_position = ids.new_tensor([0]) if action_index is not None else None
                inject_action = actions[action_index:action_index + 1] if action_index is not None else None
                logits, hidden, cache = self._forward_model(
                    step_inputs,
                    latent_positions=inject_position,
                    latent_actions=inject_action,
                    logits_to_keep=1,
                )
                if cache is None:
                    raise RuntimeError("Model discarded its KV cache during sequential replay")
        if (
            len(latent_logps) != len(trajectory.latent_positions)
            or len(stop_logps) != len(trajectory.stop_positions)
            or len(answer_logps) != len(trajectory.answer_positions)
        ):
            raise RuntimeError("Saved action positions are inconsistent with the replayed trajectory")
        empty = hidden.new_empty((0,), dtype=torch.float32)
        hdim = hidden.shape[-1]
        return TrajectoryScores(
            torch.stack(latent_logps) if latent_logps else empty,
            torch.stack(latent_means) if latent_means else empty.reshape(0, 1).expand(0, hdim),
            torch.stack(stop_logps) if stop_logps else empty,
            torch.stack(stop_probs) if stop_probs else empty.reshape(0, 1).expand(0, 2),
            torch.stack(answer_logps),
            torch.stack(answer_logits),
        )

    def score_full(self, trajectory: LatentTrajectory) -> TrajectoryScores:
        """Parallel full-sequence forward scoring over saved latent/stop/answer actions."""
        cfg, device = self.policy_config, self.device
        ids = trajectory.input_ids.to(device)
        mask = trajectory.attention_mask.to(device)
        inputs = self._complete_inputs(_device_tree(trajectory.prompt_inputs, device), ids, mask)
        inputs["use_cache"] = False
        latent_pos = trajectory.latent_positions.to(device)
        actions = trajectory.latent_actions.to(device)
        keep = ids.shape[1] - trajectory.context_length + 1
        if self.model.training:
            nonzero_dropout = [
                name for name, module in self.model.named_modules()
                if isinstance(
                    module,
                    (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d, nn.AlphaDropout, nn.FeatureAlphaDropout),
                ) and module.p != 0
            ]
            if nonzero_dropout:
                raise ValueError("Policy replay requires dropout=0; active modules: " + ", ".join(nonzero_dropout[:5]))
        logits, hidden, _ = self._forward_model(
            inputs, latent_positions=latent_pos, latent_actions=actions, logits_to_keep=keep
        )
        offset = ids.shape[1] - hidden.shape[1]
        if logits.shape[1] != hidden.shape[1]:
            raise RuntimeError("LM-head hidden/logit position mismatch")
        latent_means = hidden[0, latent_pos - 1 - offset].float()
        latent_logps = gaussian_log_prob(actions, latent_means, cfg.sigma)
        stop_pos = trajectory.stop_positions.to(device) - offset
        binary_logits = logits[0, stop_pos][:, [cfg.latent_token_id, cfg.latent_end_id]].float() / cfg.stop_temperature
        if cfg.continue_logit_bias != 0.0 and stop_pos.numel() > 0:
            binary_logits = binary_logits.clone()
            step_ks = torch.arange(stop_pos.numel(), device=device) + cfg.min_latent_steps
            mask_b = step_ks < 3
            binary_logits[mask_b, 0] = binary_logits[mask_b, 0] + float(cfg.continue_logit_bias)
        binary_logps = F.log_softmax(binary_logits, dim=-1)
        stop_logps = binary_logps.gather(1, trajectory.stop_actions.to(device)[:, None]).squeeze(1)
        answer_pos = trajectory.answer_positions.to(device) - 1 - offset
        answer_logits = logits[0, answer_pos].float() / cfg.temperature
        answer_logps = F.log_softmax(answer_logits, dim=-1).gather(
            1, trajectory.answer_ids.to(device)[:, None]
        ).squeeze(1)
        return TrajectoryScores(
            latent_logps, latent_means, stop_logps, binary_logps.exp(), answer_logps, answer_logits
        )
