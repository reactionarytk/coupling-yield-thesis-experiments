from __future__ import annotations

import json
import os
import subprocess
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any


LOCALMAPPER_BACKENDS = {"localmapper", "local", "lm"}
RXNMAPPER_V2_BACKENDS = {"rxnmapper_v2", "rxnmapper", "rxnmapper2", "rxnmapper-v2"}


class AtomMapperService:
    def __init__(self) -> None:
        self._localmapper = None
        self._load_errors: dict[str, str] = {}

    def _ensure_localmapper(self):
        if self._localmapper is not None:
            return self._localmapper
        try:
            import localmapper

            self._localmapper = localmapper.localmapper()
            return self._localmapper
        except Exception as exc:  # pragma: no cover - depends on optional package
            self._load_errors["localmapper"] = str(exc)
            raise RuntimeError(f"localmapper is unavailable: {exc}") from exc

    def map_reaction(self, reaction_smiles: str, backend: str = "localmapper") -> tuple[str | None, dict]:
        requested = normalize_backend(backend)
        if requested == "auto":
            return self._map_with_fallback(reaction_smiles, ("localmapper", "rxnmapper_v2"), requested)
        if requested == "localmapper":
            return self._map_with_handler(reaction_smiles, self._map_with_localmapper, requested)
        if requested == "rxnmapper_v2":
            return self._map_with_handler(reaction_smiles, self._map_with_rxnmapper_v2, requested)
        return None, {
            "error": f"Unsupported atom mapper backend: {backend}",
            "mapper_requested_backend": backend,
            "supported_backends": ["localmapper", "rxnmapper_v2", "auto"],
        }

    def _map_with_fallback(
        self,
        reaction_smiles: str,
        backends: tuple[str, ...],
        requested_backend: str,
    ) -> tuple[str | None, dict]:
        attempts: list[dict[str, Any]] = []
        for backend in backends:
            mapped, diagnostics = self.map_reaction(reaction_smiles, backend=backend)
            attempts.append({key: value for key, value in diagnostics.items() if key != "mapped_reaction"})
            if mapped:
                return mapped, {
                    **diagnostics,
                    "mapper_requested_backend": requested_backend,
                    "fallback_attempts": attempts,
                    "fallback_used": backend != backends[0],
                }
        return None, {
            "error": "All atom mapper backends failed.",
            "mapper_requested_backend": requested_backend,
            "fallback_attempts": attempts,
        }

    def _map_with_handler(
        self,
        reaction_smiles: str,
        handler: Callable[[str], tuple[str | None, dict]],
        requested_backend: str,
    ) -> tuple[str | None, dict]:
        try:
            mapped, diagnostics = handler(reaction_smiles)
            diagnostics = {
                "mapper_requested_backend": requested_backend,
                **diagnostics,
            }
            if mapped:
                diagnostics["mapped_reaction"] = mapped
            return mapped, diagnostics
        except Exception as exc:
            return None, {
                "error": str(exc),
                "mapper_requested_backend": requested_backend,
                "mapper_load_errors": dict(self._load_errors),
            }

    def _map_with_localmapper(self, reaction_smiles: str) -> tuple[str | None, dict]:
        mapper = self._ensure_localmapper()
        result = call_localmapper(mapper, reaction_smiles)
        if isinstance(result, dict):
            mapped = first_text(result, "mapped_rxn", "reaction_number", "rxn", "mapped_reaction")
            diagnostics = {
                "mapper_backend": "localmapper",
                "h_number": result.get("H_number"),
                "confidence": result.get("confidence"),
                "confident": result.get("confident"),
                "template": result.get("template"),
            }
        else:
            mapped = str(result) if result else None
            diagnostics = {"mapper_backend": "localmapper", "h_number": None}
        if not mapped:
            return None, {**diagnostics, "error": "localmapper returned an empty mapped reaction."}
        return mapped, compact_dict(diagnostics)

    def _map_with_rxnmapper_v2(self, reaction_smiles: str) -> tuple[str | None, dict]:
        service_url = os.getenv("RXNMAPPER_V2_URL")
        if service_url:
            return map_with_rxnmapper_v2_service(reaction_smiles, service_url)
        python_exe = rxnmapper_v2_python()
        if not python_exe:
            return None, {
                "mapper_backend": "rxnmapper_v2",
                "error": (
                    "RXNMapperv2 external Python is not configured. Set RXNMAPPER_V2_PYTHON "
                    "or create D:\\Anaconda\\envs\\rxnmapperv2\\python.exe."
                ),
            }
        worker = rxnmapper_v2_worker()
        payload = {"reaction": reaction_smiles}
        env = os.environ.copy()
        env.setdefault("HF_HOME", str(rxnmapper_v2_cache_root()))
        completed = subprocess.run(
            [str(python_exe), str(worker)],
            input=json.dumps(payload),
            text=True,
            capture_output=True,
            timeout=int(os.getenv("RXNMAPPER_V2_TIMEOUT_SECONDS", "120")),
            env=env,
            check=False,
        )
        if completed.returncode != 0:
            return None, {
                "mapper_backend": "rxnmapper_v2",
                "error": completed.stderr.strip() or completed.stdout.strip() or f"worker exited {completed.returncode}",
                "python": str(python_exe),
                "worker": str(worker),
            }
        try:
            result = json.loads(completed.stdout)
        except json.JSONDecodeError as exc:
            return None, {
                "mapper_backend": "rxnmapper_v2",
                "error": f"RXNMapperv2 worker returned non-JSON output: {exc}",
                "stdout": completed.stdout[:500],
            }
        if not isinstance(result, dict):
            return None, {"mapper_backend": "rxnmapper_v2", "error": "RXNMapperv2 returned an unexpected result."}
        mapped = first_text(result, "mapped_rxn", "mapped_reaction")
        diagnostics = {
            "mapper_backend": "rxnmapper_v2",
            "confidence": result.get("confidence"),
            "model_name": result.get("model_name"),
            "head": result.get("head"),
            "layer": result.get("layer"),
            "python": str(python_exe),
            "isolation": "subprocess",
        }
        if not mapped:
            return None, {**compact_dict(diagnostics), "error": "RXNMapperv2 returned an empty mapped reaction."}
        return mapped, compact_dict(diagnostics)


def normalize_backend(backend: str | None) -> str:
    value = str(backend or "localmapper").strip().lower()
    if value in LOCALMAPPER_BACKENDS:
        return "localmapper"
    if value in RXNMAPPER_V2_BACKENDS:
        return "rxnmapper_v2"
    if value in {"auto", "fallback"}:
        return "auto"
    return value


def call_localmapper(mapper: Any, reaction_smiles: str) -> Any:
    try:
        return mapper.get_atom_map(reaction_smiles, return_dict=True)
    except TypeError:
        return mapper.get_atom_map(reaction_smiles)


def first_text(payload: dict[str, Any], *keys: str) -> str | None:
    for key in keys:
        value = payload.get(key)
        if value:
            return str(value)
    return None


def compact_dict(payload: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in payload.items() if value is not None}


def rxnmapper_v2_python() -> Path | None:
    configured = os.getenv("RXNMAPPER_V2_PYTHON")
    candidates = [
        Path(configured).expanduser() if configured else None,
        Path(r"D:\Anaconda\envs\rxnmapperv2\python.exe"),
        Path(r"D:\Anaconda\envs\rxnmapper_v2\python.exe"),
    ]
    for candidate in candidates:
        if candidate and candidate.exists():
            return candidate.resolve()
    return None


def map_with_rxnmapper_v2_service(reaction_smiles: str, service_url: str) -> tuple[str | None, dict]:
    url = service_url.rstrip("/") + "/map"
    payload = json.dumps({"reaction": reaction_smiles}).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=int(os.getenv("RXNMAPPER_V2_TIMEOUT_SECONDS", "120"))) as response:
            result = json.loads(response.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        return None, {"mapper_backend": "rxnmapper_v2", "error": str(exc), "service_url": service_url}
    except json.JSONDecodeError as exc:
        return None, {"mapper_backend": "rxnmapper_v2", "error": f"service returned non-JSON output: {exc}", "service_url": service_url}
    if not isinstance(result, dict):
        return None, {"mapper_backend": "rxnmapper_v2", "error": "service returned an unexpected payload.", "service_url": service_url}
    mapped = first_text(result, "mapped_rxn", "mapped_reaction")
    diagnostics = {
        "mapper_backend": "rxnmapper_v2",
        "confidence": result.get("confidence"),
        "model_name": result.get("model_name"),
        "head": result.get("head"),
        "layer": result.get("layer"),
        "service_url": service_url,
        "isolation": "http_service",
    }
    if not mapped:
        return None, {**compact_dict(diagnostics), "error": str(result.get("error") or "service returned an empty mapped reaction.")}
    return mapped, compact_dict(diagnostics)


def rxnmapper_v2_worker() -> Path:
    return Path(__file__).resolve().parents[2] / "scripts" / "rxnmapper_v2_worker.py"


def rxnmapper_v2_cache_root() -> Path:
    configured = os.getenv("RXNMAPPER_V2_HF_HOME")
    if configured:
        path = Path(configured).expanduser()
    else:
        try:
            from app.core.paths import ensure_workspace

            path = ensure_workspace() / "hf_cache" / "rxnmapper_v2"
        except Exception:
            path = Path.cwd() / "workspace" / "hf_cache" / "rxnmapper_v2"
    path.mkdir(parents=True, exist_ok=True)
    return path.resolve()


atom_mapper_service = AtomMapperService()
