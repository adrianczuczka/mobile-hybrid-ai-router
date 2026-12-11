"""Real external System-One Decision Model API clients (Jev, Cloudflare Clef, Microsoft Decision-1).

All three connectors implement :class:`system_one_lab.protocol.SystemOneModel`
using ``httpx.Client`` with typed ``Choice`` / ``Noul`` / ``Score`` wire schemas,
calibrated probability parsing, 3-lane deferral mapping, and strict fail-fast
behavior (:class:`SystemOneUnconfiguredError`) whenever required credentials are
unset. No fake or simulated fallback decisions are ever emitted.
"""

from __future__ import annotations

import math
import os
import time
from collections.abc import Mapping, Sequence
from types import TracebackType
from typing import Any, Self

import httpx

from system_one_lab.hypotheses import SelectiveLanePolicy
from system_one_lab.protocol import (
    CANONICAL_CLASSES,
    DIFFICULTY_LEVELS,
    MOBILE_ROUTING_SCHEMA,
    SystemOneDecision,
    SystemOneQuestionSchema,
    build_mobile_routing_decision,
    normalized_shannon_entropy,
)

DEFAULT_EXTERNAL_LANE_POLICY: SelectiveLanePolicy = SelectiveLanePolicy(
    tau_auto_conf=0.80,
    tau_cascade_conf=0.60,
    tau_defer_epistemic=0.35,
)


class SystemOneUnconfiguredError(RuntimeError):
    """Raised immediately when an external System-One API connector lacks required credentials."""


class SystemOneConnectorError(RuntimeError):
    """Raised on HTTP, network, envelope, or schema errors from an external System-One API."""


def _require_finite_prob(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SystemOneConnectorError(
            f"Expected numeric probability for {field_name!r}, got {type(value).__name__}."
        )
    f = float(value)
    if not math.isfinite(f):
        raise SystemOneConnectorError(f"Non-finite probability for {field_name!r}: {value!r}")
    return f


def _extract_class_probabilities(payload: Mapping[str, Any]) -> tuple[float, float, float, float]:
    """Extract and normalize canonical 4-class probabilities from a typed System-One response."""
    raw_map: Any = None
    choices = payload.get("choices")
    if isinstance(choices, Mapping):
        intent_entry = choices.get("intent_class")
        if isinstance(intent_entry, Mapping):
            raw_map = intent_entry.get("probabilities")
            if raw_map is None and isinstance(intent_entry.get("distribution"), Mapping):
                raw_map = intent_entry.get("distribution")
    if raw_map is None and isinstance(payload.get("probabilities"), Mapping):
        raw_map = payload["probabilities"]
    if raw_map is None and isinstance(payload.get("class_probabilities"), Mapping):
        raw_map = payload["class_probabilities"]

    if not isinstance(raw_map, Mapping):
        raise SystemOneConnectorError(
            "External System-One response missing 'choices.intent_class.probabilities' mapping."
        )

    vals: list[float] = []
    for cls_name in CANONICAL_CLASSES:
        if cls_name not in raw_map:
            raise SystemOneConnectorError(
                f"External System-One response missing probability for canonical class {cls_name!r}."
            )
        p = _require_finite_prob(raw_map[cls_name], f"probabilities.{cls_name}")
        if p < 0.0:
            raise SystemOneConnectorError(
                f"Negative probability for canonical class {cls_name!r}: {p}"
            )
        vals.append(p)

    total = sum(vals)
    if total <= 0.0:
        raise SystemOneConnectorError("Canonical class probabilities sum to 0.0.")
    return (vals[0] / total, vals[1] / total, vals[2] / total, vals[3] / total)


def _extract_noul_probabilities(payload: Mapping[str, Any]) -> dict[str, float] | None:
    """Extract calibrated orthogonal Noul probabilities if returned by the remote model."""
    raw_nouls = payload.get("nouls")
    if not isinstance(raw_nouls, Mapping):
        return None
    parsed: dict[str, float] = {}
    for q in MOBILE_ROUTING_SCHEMA.nouls:
        if q.name not in raw_nouls:
            continue
        entry = raw_nouls[q.name]
        if isinstance(entry, Mapping):
            if "probability_true" in entry:
                raw_p = _require_finite_prob(
                    entry["probability_true"], f"nouls.{q.name}.probability_true"
                )
            elif "probability" in entry:
                raw_p = _require_finite_prob(entry["probability"], f"nouls.{q.name}.probability")
            elif "p_true" in entry:
                raw_p = _require_finite_prob(entry["p_true"], f"nouls.{q.name}.p_true")
            else:
                raise SystemOneConnectorError(
                    f"Noul entry {q.name!r} missing 'probability_true' or 'probability'."
                )
        else:
            raw_p = _require_finite_prob(entry, f"nouls.{q.name}")
        parsed[q.name] = max(0.0, min(1.0, raw_p))
    return parsed or None


def _extract_difficulty_distribution(
    payload: Mapping[str, Any],
) -> tuple[float, float, float, float, float] | None:
    """Extract 5-level difficulty Score distribution if returned by the remote model."""
    raw_scores = payload.get("scores")
    if not isinstance(raw_scores, Mapping):
        return None
    entry = raw_scores.get("difficulty_level")
    if not isinstance(entry, Mapping):
        return None
    if "level_probabilities" in entry:
        raw_seq = entry["level_probabilities"]
        if not isinstance(raw_seq, Sequence) or isinstance(raw_seq, (str, bytes)):
            raise SystemOneConnectorError("scores.difficulty_level.level_probabilities must be a list.")
        if len(raw_seq) != len(DIFFICULTY_LEVELS):
            raise SystemOneConnectorError(
                f"scores.difficulty_level.level_probabilities must have length {len(DIFFICULTY_LEVELS)}."
            )
        vals = [
            max(0.0, _require_finite_prob(v, f"difficulty_level[{i}]"))
            for i, v in enumerate(raw_seq)
        ]
    elif isinstance(entry.get("probabilities"), Mapping):
        prob_map = entry["probabilities"]
        vals = [
            max(0.0, _require_finite_prob(prob_map.get(lvl, 0.0), f"difficulty_level.{lvl}"))
            for lvl in DIFFICULTY_LEVELS
        ]
    else:
        return None

    total = sum(vals)
    if total <= 0.0:
        return None
    return (
        vals[0] / total,
        vals[1] / total,
        vals[2] / total,
        vals[3] / total,
        vals[4] / total,
    )


def _extract_uncertainty_fields(payload: Mapping[str, Any]) -> tuple[float, float]:
    """Extract ``(epistemic_uncertainty, ood_distance)`` from standard response fields."""
    epistemic = 0.0
    ood_dist = 0.0
    unc = payload.get("uncertainty")
    if isinstance(unc, Mapping):
        if "epistemic" in unc:
            epistemic = _require_finite_prob(unc["epistemic"], "uncertainty.epistemic")
        elif "epistemic_uncertainty" in unc:
            epistemic = _require_finite_prob(
                unc["epistemic_uncertainty"], "uncertainty.epistemic_uncertainty"
            )
        if "ood_distance" in unc:
            ood_dist = max(0.0, _require_finite_prob(unc["ood_distance"], "uncertainty.ood_distance"))

    if "epistemic_uncertainty" in payload:
        epistemic = _require_finite_prob(payload["epistemic_uncertainty"], "epistemic_uncertainty")
    elif isinstance(payload.get("choices"), Mapping):
        intent_entry = payload["choices"].get("intent_class")
        if isinstance(intent_entry, Mapping) and "epistemic_uncertainty" in intent_entry:
            epistemic = _require_finite_prob(
                intent_entry["epistemic_uncertainty"],
                "choices.intent_class.epistemic_uncertainty",
            )

    if "ood_distance" in payload:
        ood_dist = max(0.0, _require_finite_prob(payload["ood_distance"], "ood_distance"))

    return max(0.0, min(1.0, epistemic)), ood_dist


def _parse_system_one_response(
    *,
    model_id: str,
    payload: Mapping[str, Any],
    lane_policy: SelectiveLanePolicy,
    latency_ms: float,
) -> SystemOneDecision:
    """Convert a parsed JSON response object into a canonical :class:`SystemOneDecision`."""
    class_probs = _extract_class_probabilities(payload)
    noul_probs = _extract_noul_probabilities(payload)
    diff_probs = _extract_difficulty_distribution(payload)
    epistemic, ood_dist = _extract_uncertainty_fields(payload)

    if "p_cloud" in payload:
        p_cloud = max(0.0, min(1.0, _require_finite_prob(payload["p_cloud"], "p_cloud")))
    else:
        p_cloud = max(0.0, min(1.0, class_probs[2] + class_probs[3]))

    if "confidence" in payload:
        confidence = max(0.0, min(1.0, _require_finite_prob(payload["confidence"], "confidence")))
    else:
        confidence = max(p_cloud, 1.0 - p_cloud)

    aleatoric = (
        max(
            0.0,
            min(
                1.0,
                _require_finite_prob(payload["aleatoric_uncertainty"], "aleatoric_uncertainty"),
            ),
        )
        if "aleatoric_uncertainty" in payload
        else normalized_shannon_entropy(class_probs)
    )
    lane = lane_policy.assign(confidence, epistemic)

    return build_mobile_routing_decision(
        model_id=model_id,
        class_probabilities=class_probs,
        p_cloud=p_cloud,
        confidence=confidence,
        aleatoric_uncertainty=aleatoric,
        epistemic_uncertainty=epistemic,
        ood_distance=ood_dist,
        lane=lane,
        latency_ms=latency_ms,
        noul_probabilities=noul_probs,
        difficulty_level_probabilities=diff_probs,
    )


class _BaseExternalSystemOneClient:
    """Shared ``httpx.Client`` lifecycle and batch evaluation base for external connectors."""

    model_id: str
    family: str = "external_system_one_api"
    description: str

    def __init__(
        self,
        *,
        schema: SystemOneQuestionSchema = MOBILE_ROUTING_SCHEMA,
        lane_policy: SelectiveLanePolicy = DEFAULT_EXTERNAL_LANE_POLICY,
        timeout_seconds: float = 15.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.schema = schema
        self.lane_policy = lane_policy
        self.timeout_seconds = float(timeout_seconds)
        self._owns_client = client is None
        self._client: httpx.Client = (
            client if client is not None else httpx.Client(timeout=self.timeout_seconds)
        )

    def close(self) -> None:
        """Close the underlying ``httpx.Client`` if owned by this connector."""
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def _post_json(
        self,
        url: str,
        *,
        headers: Mapping[str, str],
        body: Mapping[str, Any],
    ) -> tuple[dict[str, Any], float]:
        t0 = time.perf_counter()
        try:
            response = self._client.post(url, headers=dict(headers), json=dict(body))
        except httpx.HTTPError as exc:
            raise SystemOneConnectorError(
                f"{self.model_id}: HTTP transport error calling {url}: {exc}"
            ) from exc
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        if response.is_error:
            snippet = response.text[:300].strip()
            raise SystemOneConnectorError(
                f"{self.model_id}: HTTP {response.status_code} from {url}: {snippet}"
            )

        try:
            data = response.json()
        except ValueError as exc:
            raise SystemOneConnectorError(
                f"{self.model_id}: invalid JSON payload from {url}: {exc}"
            ) from exc

        if not isinstance(data, dict):
            raise SystemOneConnectorError(
                f"{self.model_id}: expected JSON object from {url}, got {type(data).__name__}."
            )
        return data, elapsed_ms

    def decide(self, prompt: str) -> SystemOneDecision:
        raise NotImplementedError

    def decide_batch(self, prompts: Sequence[str]) -> list[SystemOneDecision]:
        return [self.decide(prompt) for prompt in prompts]


class JevSystemOneClient(_BaseExternalSystemOneClient):
    """Real ``httpx.Client`` adapter for TypeSafe AI's Jev System-One Decision API.

    Posts the canonical ``Choice`` / ``Noul`` / ``Score`` schema from
    :data:`MOBILE_ROUTING_SCHEMA` to ``POST {base_url}/v1/decide``.
    Requires ``JEV_API_KEY`` or an explicit ``api_key`` argument.
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str = "https://api.typesafe.ai",
        model: str = "jev-1",
        schema: SystemOneQuestionSchema = MOBILE_ROUTING_SCHEMA,
        lane_policy: SelectiveLanePolicy = DEFAULT_EXTERNAL_LANE_POLICY,
        timeout_seconds: float = 15.0,
        client: httpx.Client | None = None,
    ) -> None:
        resolved_key = (
            api_key.strip() if api_key is not None else os.environ.get("JEV_API_KEY", "").strip()
        )
        if not resolved_key:
            raise SystemOneUnconfiguredError(
                "JevSystemOneClient requires JEV_API_KEY in the environment or an explicit api_key."
            )
        super().__init__(
            schema=schema,
            lane_policy=lane_policy,
            timeout_seconds=timeout_seconds,
            client=client,
        )
        self._api_key = resolved_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.endpoint_url = f"{self.base_url}/v1/decide"
        self.model_id = f"external_jev_{model.replace('/', '_')}"
        self.description = (
            f"TypeSafe AI Jev System-One API client ({model} via {self.endpoint_url})."
        )

    def decide(self, prompt: str) -> SystemOneDecision:
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        body: dict[str, Any] = {
            "model": self.model,
            "input": prompt,
            "schema": self.schema.to_dict(),
            "return_probabilities": True,
            "return_uncertainty": True,
        }
        data, elapsed_ms = self._post_json(self.endpoint_url, headers=headers, body=body)
        return _parse_system_one_response(
            model_id=self.model_id,
            payload=data,
            lane_policy=self.lane_policy,
            latency_ms=elapsed_ms,
        )


class CloudflareClefClient(_BaseExternalSystemOneClient):
    """Real ``httpx.Client`` adapter for Cloudflare Workers AI ``@cf/cloudflare/clef-flash``.

    Posts a Jev-compatible typed schema to
    ``POST {base_url}/client/v4/accounts/{account_id}/ai/run/{model}``.
    Requires ``CLOUDFLARE_API_TOKEN`` and ``CLOUDFLARE_ACCOUNT_ID``.
    """

    def __init__(
        self,
        *,
        api_token: str | None = None,
        account_id: str | None = None,
        base_url: str = "https://api.cloudflare.com",
        model: str = "@cf/cloudflare/clef-flash",
        schema: SystemOneQuestionSchema = MOBILE_ROUTING_SCHEMA,
        lane_policy: SelectiveLanePolicy = DEFAULT_EXTERNAL_LANE_POLICY,
        timeout_seconds: float = 15.0,
        client: httpx.Client | None = None,
    ) -> None:
        resolved_token = (
            api_token.strip()
            if api_token is not None
            else os.environ.get("CLOUDFLARE_API_TOKEN", "").strip()
        )
        resolved_account = (
            account_id.strip()
            if account_id is not None
            else os.environ.get("CLOUDFLARE_ACCOUNT_ID", "").strip()
        )
        missing: list[str] = []
        if not resolved_token:
            missing.append("CLOUDFLARE_API_TOKEN")
        if not resolved_account:
            missing.append("CLOUDFLARE_ACCOUNT_ID")
        if missing:
            raise SystemOneUnconfiguredError(
                f"CloudflareClefClient requires {', '.join(missing)} in the environment or explicit arguments."
            )
        super().__init__(
            schema=schema,
            lane_policy=lane_policy,
            timeout_seconds=timeout_seconds,
            client=client,
        )
        self._api_token = resolved_token
        self.account_id = resolved_account
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.endpoint_url = (
            f"{self.base_url}/client/v4/accounts/{self.account_id}/ai/run/{self.model}"
        )
        self.model_id = "external_cloudflare_clef_flash"
        self.description = (
            f"Cloudflare Workers AI Clef System-One API client ({model} via Workers AI)."
        )

    def decide(self, prompt: str) -> SystemOneDecision:
        headers = {
            "Authorization": f"Bearer {self._api_token}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        body: dict[str, Any] = {
            "input": prompt,
            "schema": self.schema.to_dict(),
            "return_probabilities": True,
            "return_uncertainty": True,
        }
        data, elapsed_ms = self._post_json(self.endpoint_url, headers=headers, body=body)
        if data.get("success") is False:
            errors = data.get("errors", [])
            raise SystemOneConnectorError(
                f"{self.model_id}: Cloudflare API returned success=false: {errors!r}"
            )
        result = data.get("result")
        if not isinstance(result, Mapping):
            raise SystemOneConnectorError(
                f"{self.model_id}: Cloudflare API envelope missing object 'result'."
            )
        return _parse_system_one_response(
            model_id=self.model_id,
            payload=result,
            lane_policy=self.lane_policy,
            latency_ms=elapsed_ms,
        )


class MicrosoftDecisionClient(_BaseExternalSystemOneClient):
    """Real ``httpx.Client`` adapter for Microsoft Decision-1 (``microsoft/microsoft-decision-1.1``).

    Posts typed ``Choice`` / ``Noul`` / ``Score`` questions to
    ``POST {base_url}/v1/decisions``. Reads ``MS_DECISION_API_KEY`` or falls back
    to ``OPENROUTER_API_KEY``.
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str = "https://openrouter.ai/api",
        model: str = "microsoft/microsoft-decision-1.1",
        schema: SystemOneQuestionSchema = MOBILE_ROUTING_SCHEMA,
        lane_policy: SelectiveLanePolicy = DEFAULT_EXTERNAL_LANE_POLICY,
        timeout_seconds: float = 15.0,
        client: httpx.Client | None = None,
    ) -> None:
        if api_key is not None:
            resolved_key = api_key.strip()
        else:
            resolved_key = (
                os.environ.get("MS_DECISION_API_KEY", "").strip()
                or os.environ.get("OPENROUTER_API_KEY", "").strip()
            )
        if not resolved_key:
            raise SystemOneUnconfiguredError(
                "MicrosoftDecisionClient requires MS_DECISION_API_KEY or OPENROUTER_API_KEY "
                "in the environment, or an explicit api_key."
            )
        super().__init__(
            schema=schema,
            lane_policy=lane_policy,
            timeout_seconds=timeout_seconds,
            client=client,
        )
        self._api_key = resolved_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.endpoint_url = f"{self.base_url}/v1/decisions"
        self.model_id = "external_microsoft_decision_1"
        self.description = (
            f"Microsoft Decision-1 API client ({model} via {self.endpoint_url})."
        )

    def decide(self, prompt: str) -> SystemOneDecision:
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        schema_dict = self.schema.to_dict()
        body: dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "schema": schema_dict,
            "questions": {
                "choices": schema_dict["choices"],
                "nouls": schema_dict["nouls"],
                "scores": schema_dict["scores"],
            },
            "calibrate": True,
            "return_probabilities": True,
        }
        data, elapsed_ms = self._post_json(self.endpoint_url, headers=headers, body=body)
        payload: Mapping[str, Any] = (
            data["decision"] if isinstance(data.get("decision"), Mapping) else data
        )
        return _parse_system_one_response(
            model_id=self.model_id,
            payload=payload,
            lane_policy=self.lane_policy,
            latency_ms=elapsed_ms,
        )


def describe_external_connector_status() -> dict[str, dict[str, Any]]:
    """Return non-secret configuration status for all 3 external System-One connectors."""
    jev_ready = bool(os.environ.get("JEV_API_KEY", "").strip())
    cf_token = bool(os.environ.get("CLOUDFLARE_API_TOKEN", "").strip())
    cf_acct = bool(os.environ.get("CLOUDFLARE_ACCOUNT_ID", "").strip())
    ms_ready = bool(
        os.environ.get("MS_DECISION_API_KEY", "").strip()
        or os.environ.get("OPENROUTER_API_KEY", "").strip()
    )
    return {
        "jev": {
            "configured": jev_ready,
            "required_env": ["JEV_API_KEY"],
            "default_endpoint": "https://api.typesafe.ai/v1/decide",
        },
        "cloudflare_clef": {
            "configured": cf_token and cf_acct,
            "required_env": ["CLOUDFLARE_API_TOKEN", "CLOUDFLARE_ACCOUNT_ID"],
            "default_model": "@cf/cloudflare/clef-flash",
        },
        "microsoft_decision_1": {
            "configured": ms_ready,
            "required_env": ["MS_DECISION_API_KEY | OPENROUTER_API_KEY"],
            "default_model": "microsoft/microsoft-decision-1.1",
        },
    }
