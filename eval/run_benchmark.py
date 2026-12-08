"""Isolated 70-task Codex CLI benchmark runner.

Follows plugin_spec.md Section 3.2 and Round-1/Round-2 audit isolation rules strictly:
- Stages a PLUGIN-ONLY local marketplace copy (`.agents/plugins/marketplace.json` +
  `plugins/lqcd-master/` ONLY — never registers REPO_ROOT as a marketplace!)
- Content-addressed `CODEX_HOME` keyed on the verified staged plugin SHA-256 (detects
  stale skills or mismatched marketplace trees and rebuilds cleanly)
- Fresh empty per-attempt `HOME` (`empty_home_<attempt>`) with zero user skill leakage
- Sanitized minimal environment merging BOTH `NO_PROXY` and `no_proxy` + loopback entries
- Fresh per-attempt candidate workspace outside REPO_ROOT with evaluator-owned metadata
  stored outside the candidate workspace
- Streaming bounded stderr/stdout capture & unconditional process-group (`killpg`) reaping
- Immutable generation provenance on `--grade-only` (strict typed checks, never overwrites
  original model/generation fingerprint) and complete `--resume` fingerprinting covering
  generation, grader, `main.py`, AND `submit.sh`
- Honest MCP telemetry tracking started, completed-succeeded, completed-failed, and
  interrupted tool/MCP calls
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from eval.grade_benchmark import (  # noqa: E402
    CATEGORIES,
    DEFAULT_CACHE_DIR,
    DEFAULT_MASS_SHIFT,
    DEFAULT_REF_DIR,
    MAX_RANK_LOG_BYTES,
    REPO_ROOT,
    TaskSpec,
    _BoundedStreamCollector,
    _kill_pgid,
    _manifest_filename,
    _sanitize_json,
    build_task_catalog,
    compute_grader_fingerprint,
    compute_mock_pyquda_fingerprint,
    generate_mock_references,
    grade_task,
    write_summary_report,
)

DEFAULT_CODEX_BIN = os.environ.get("CODEX_BIN") or shutil.which("codex") or "/opt/homebrew/bin/codex"
DEFAULT_MODEL = os.environ.get("CODEX_MODEL", "gpt-5.4")
DEFAULT_REASONING_EFFORT = "high"
DEFAULT_AUTH_JSON = os.environ.get(
    "CODEX_AUTH_JSON",
    str(Path.home() / ".codex" / "auth.json"),
)
DEFAULT_BENCH_ROOT = Path("/tmp/lqcd-codex-bench")
PLUGIN_SPEC = "lqcd-master@lqcd-master-marketplace"
MAX_CODEX_JSONL_BYTES = 16 * 1024 * 1024  # 16 MiB streaming cap for JSONL event stream

RUNNER_ISOLATION_MODEL = "same_user_content_addressed_codex_home_plugin_only_marketplace"
RUNNER_ISOLATION_NOTE = (
    "Codex runs under the same OS user with workspace-write, a content-addressed CODEX_HOME "
    "verified against the staged plugin-only marketplace, and a fresh empty per-attempt HOME; "
    "kernel-enforced read denial against repository/references/credentials requires a separate "
    "OS account, container, or VM."
)


# ---------------------------------------------------------------------------
# Fingerprinting, Proxy Merging & Plugin-Only Marketplace Staging
# ---------------------------------------------------------------------------

def _compute_dir_payload_sha256(root_dir: Path) -> str:
    """Compute deterministic SHA-256 over all non-cache files inside a directory tree."""
    h = hashlib.sha256()
    root_dir = Path(root_dir)
    if not root_dir.is_dir():
        return h.hexdigest()
    for p in sorted(root_dir.rglob("*")):
        if p.is_dir() or "__pycache__" in p.parts or p.suffix in (".pyc", ".pyo") or p.name == ".DS_Store":
            continue
        rel = p.relative_to(root_dir).as_posix()
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def compute_plugin_tree_sha256(root_dir: Path = REPO_ROOT) -> str:
    """Compute deterministic SHA-256 over `.agents/plugins/marketplace.json` and `plugins/lqcd-master/`."""
    h = hashlib.sha256()
    targets = [
        Path(root_dir) / ".agents" / "plugins" / "marketplace.json",
        Path(root_dir) / "plugins" / "lqcd-master",
    ]
    for tgt in targets:
        if tgt.is_file():
            h.update(tgt.name.encode("utf-8"))
            h.update(b"\0")
            h.update(tgt.read_bytes())
            h.update(b"\0")
        elif tgt.is_dir():
            for p in sorted(tgt.rglob("*")):
                if p.is_dir() or "__pycache__" in p.parts or p.suffix in (".pyc", ".pyo") or p.name == ".DS_Store":
                    continue
                rel = p.relative_to(tgt).as_posix()
                h.update(rel.encode("utf-8"))
                h.update(b"\0")
                h.update(p.read_bytes())
                h.update(b"\0")
    return h.hexdigest()


def merge_no_proxy(existing: str, required: Sequence[str] = ("127.0.0.1", "localhost")) -> str:
    """Merge and deduplicate loopback exclusions into an existing NO_PROXY string."""
    items: List[str] = []
    seen = set()
    for part in (existing.split(",") if existing else []):
        tok = part.strip()
        if tok and tok not in seen:
            items.append(tok)
            seen.add(tok)
    for req in required:
        if req not in seen:
            items.append(req)
            seen.add(req)
    return ",".join(items)


def build_sanitized_codex_env(
    codex_home: Path,
    fake_home: Path,
    *,
    base_env: Optional[Dict[str, str]] = None,
    tmpdir: Optional[Path] = None,
) -> Dict[str, str]:
    """Construct a minimal sanitized environment for Codex execution (zero host/repo leakage)."""
    src = os.environ if base_env is None else base_env
    env: Dict[str, str] = {}
    for key in ("PATH", "LANG", "LC_ALL", "TERM", "HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        if key in src and src[key]:
            env[key] = src[key]
    env.setdefault("PATH", "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin")
    env["HOME"] = str(Path(fake_home).resolve())
    env["CODEX_HOME"] = str(Path(codex_home).resolve())
    if tmpdir is not None:
        env["TMPDIR"] = str(Path(tmpdir).resolve())
    # Merge BOTH uppercase NO_PROXY and lowercase no_proxy before deduplicating (P2 #2)!
    combined_no_proxy = ",".join(
        val for val in (src.get("NO_PROXY"), src.get("no_proxy")) if val and val.strip()
    )
    merged_no_proxy = merge_no_proxy(combined_no_proxy)
    env["NO_PROXY"] = merged_no_proxy
    env["no_proxy"] = merged_no_proxy
    return env


def stage_plugin_only_marketplace(
    stage_dir: Path,
    repo_root: Path = REPO_ROOT,
) -> Path:
    """Stage ONLY `.agents/plugins/marketplace.json` and `plugins/lqcd-master/` into `stage_dir`.

    Ensures `codex plugin marketplace add` NEVER receives or records the full repository
    checkout path containing `benchmark/`, `experiments/`, or `eval/mock_references/`.
    """
    stage_dir = Path(stage_dir).resolve()
    repo_root = Path(repo_root).resolve()
    mp_src = repo_root / ".agents" / "plugins" / "marketplace.json"
    plug_src = repo_root / "plugins" / "lqcd-master"
    if not mp_src.is_file():
        raise FileNotFoundError(f"Marketplace manifest missing: {mp_src}")
    if not plug_src.is_dir():
        raise FileNotFoundError(f"Plugin directory missing: {plug_src}")

    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    mp_dst = stage_dir / ".agents" / "plugins" / "marketplace.json"
    mp_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(mp_src, mp_dst)

    plug_dst = stage_dir / "plugins" / "lqcd-master"
    shutil.copytree(
        plug_src,
        plug_dst,
        symlinks=False,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo", ".DS_Store"),
    )
    return stage_dir


def _parse_simple_toml_sections(text: str) -> Dict[str, Dict[str, Any]]:
    """Minimal strict parser for Codex config.toml sections and scalar values (Python 3.9 compatible)."""
    sections: Dict[str, Dict[str, Any]] = {"": {}}
    cur_section = ""
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("[") and line.endswith("]") and not line.startswith("[["):
            cur_section = line[1:-1].strip()
            sections.setdefault(cur_section, {})
            continue
        if "=" not in line:
            continue
        key, val_s = line.split("=", 1)
        key = key.strip()
        val_s = val_s.strip()
        # Strip inline comment outside quoted string
        if val_s.startswith('"'):
            # Parse JSON-compatible double-quoted string
            try:
                val, _ = json.JSONDecoder().raw_decode(val_s)
            except Exception:
                val = val_s.strip('"')
        elif val_s.startswith("'"):
            end_q = val_s.find("'", 1)
            val = val_s[1:end_q] if end_q != -1 else val_s.strip("'")
        else:
            val_clean = val_s.split("#", 1)[0].strip()
            if val_clean == "true":
                val = True
            elif val_clean == "false":
                val = False
            else:
                val = val_clean
        sections.setdefault(cur_section, {})[key] = val
    return sections


def _read_user_codex_config(user_config_path: Optional[Path] = None) -> Dict[str, Any]:
    """Read top-level scalar settings from the user's `~/.codex/config.toml` if present."""
    cfg_path = (
        Path(user_config_path)
        if user_config_path is not None
        else Path(os.environ.get("CODEX_USER_CONFIG") or (Path.home() / ".codex" / "config.toml"))
    )
    if not cfg_path.is_file():
        return {}
    try:
        secs = _parse_simple_toml_sections(cfg_path.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return {}
    root = secs.get("", {})
    return root if isinstance(root, dict) else {}


def resolve_codex_endpoint_settings(
    *,
    openai_base_url: Optional[str] = None,
    model_catalog_json: Optional[str] = None,
    user_config_path: Optional[Path] = None,
) -> Tuple[Optional[str], Optional[str]]:
    """Resolve optional `openai_base_url` and `model_catalog_json` for isolated Codex runs.

    Precedence for each setting:
    1. Explicit argument (if not `None`; empty string disables the key)
    2. Environment variable (`CODEX_OPENAI_BASE_URL` / `CODEX_MODEL_CATALOG_JSON`;
       empty string disables inheriting from `~/.codex/config.toml`)
    3. Top-level key in `~/.codex/config.toml` if present
    4. `None` (omitted from isolated `config.toml` so standard OpenAI Codex works out of the box)
    """
    user_root: Optional[Dict[str, Any]] = None

    def _resolve_one(explicit: Optional[str], env_key: str, toml_key: str) -> Optional[str]:
        nonlocal user_root
        if explicit is not None:
            val = explicit.strip()
            return val or None
        if env_key in os.environ:
            val = os.environ[env_key].strip()
            return val or None
        if user_root is None:
            user_root = _read_user_codex_config(user_config_path)
        raw = user_root.get(toml_key)
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
        return None

    return (
        _resolve_one(openai_base_url, "CODEX_OPENAI_BASE_URL", "openai_base_url"),
        _resolve_one(model_catalog_json, "CODEX_MODEL_CATALOG_JSON", "model_catalog_json"),
    )


def preflight_codex_prerequisites(
    *,
    codex_bin: str = DEFAULT_CODEX_BIN,
    auth_json: Path = Path(DEFAULT_AUTH_JSON),
    model_catalog_json: Optional[str] = None,
) -> None:
    """Verify required external Codex binary and auth/catalog files exist before launching."""
    _, resolved_catalog = resolve_codex_endpoint_settings(model_catalog_json=model_catalog_json)
    if not (os.path.isfile(codex_bin) and os.access(codex_bin, os.X_OK)):
        raise FileNotFoundError(
            f"Codex CLI binary not found or not executable: {codex_bin!r} (pass --codex-bin)"
        )
    if not Path(auth_json).is_file():
        raise FileNotFoundError(
            f"Codex auth.json not found: {auth_json} (set CODEX_AUTH_JSON or sign into Codex)"
        )
    if resolved_catalog and not Path(resolved_catalog).is_file():
        raise FileNotFoundError(
            f"Codex model catalog JSON not found: {resolved_catalog} (set CODEX_MODEL_CATALOG_JSON)"
        )


# ---------------------------------------------------------------------------
# Content-Addressed Isolated CODEX_HOME & FAKE_HOME Setup (P0 #2 & P1 #5)
# ---------------------------------------------------------------------------

def render_isolated_config_toml(
    *,
    model: str = DEFAULT_MODEL,
    reasoning_effort: str = DEFAULT_REASONING_EFFORT,
    openai_base_url: Optional[str] = None,
    model_catalog_json: Optional[str] = None,
) -> str:
    lines = [
        f"# Isolation boundary: {RUNNER_ISOLATION_MODEL}",
        f"# {RUNNER_ISOLATION_NOTE}",
        f"model = {json.dumps(model)}",
        f"model_reasoning_effort = {json.dumps(reasoning_effort)}",
    ]
    if openai_base_url and openai_base_url.strip():
        lines.append(f"openai_base_url = {json.dumps(openai_base_url.strip())}")
    if model_catalog_json and model_catalog_json.strip():
        lines.append(f"model_catalog_json = {json.dumps(model_catalog_json.strip())}")
    lines.extend(
        [
            'sandbox_mode = "workspace-write"',
            'approval_policy = "never"',
            'web_search = "disabled"',
            "",
            "[features]",
            "apps = false",
            "memories = false",
            "remote_plugin = false",
        ]
    )
    return "\n".join(lines) + "\n"


def _config_toml_has_valid_setup(
    config_text: str,
    expected_manifest: Dict[str, Any],
    staged_mp: Path,
    *,
    install_plugin: bool,
) -> bool:
    """Verify config.toml retains isolated base settings and active plugin/marketplace registration."""
    secs = _parse_simple_toml_sections(config_text)
    root = secs.get("", {})
    expected_base_url = expected_manifest.get("openai_base_url") or None
    expected_catalog = expected_manifest.get("model_catalog_json") or None
    if (
        root.get("model") != expected_manifest.get("model")
        or root.get("model_reasoning_effort") != expected_manifest.get("reasoning_effort")
        or root.get("openai_base_url") != expected_base_url
        or root.get("model_catalog_json") != expected_catalog
        or root.get("sandbox_mode") != "workspace-write"
        or root.get("approval_policy") != "never"
        or root.get("web_search") != "disabled"
    ):
        return False

    feats = secs.get("features", {})
    if feats.get("apps") is not False or feats.get("memories") is not False or feats.get("remote_plugin") is not False:
        return False

    if install_plugin:
        mp_sec = (
            secs.get("marketplaces.lqcd-master-marketplace")
            or secs.get('marketplaces."lqcd-master-marketplace"')
            or {}
        )
        mp_src = mp_sec.get("source")
        if mp_sec.get("source_type") != "local" or not isinstance(mp_src, str) or not mp_src:
            return False
        try:
            if Path(mp_src).resolve() != Path(staged_mp).resolve():
                return False
        except Exception:
            return False

        plug_sec = secs.get(f'plugins."{PLUGIN_SPEC}"') or secs.get(f"plugins.{PLUGIN_SPEC}") or {}
        if plug_sec.get("enabled") is not True:
            return False

        # Reject unexpected extra enabled plugins
        for sec_name, sec_vals in secs.items():
            if sec_name.startswith("plugins.") and sec_name not in (f'plugins."{PLUGIN_SPEC}"', f"plugins.{PLUGIN_SPEC}"):
                if sec_vals.get("enabled") is True:
                    return False
    return True


def _locate_installed_plugin_dir(codex_home: Path, relpath: Optional[str] = None) -> Optional[Path]:
    """Locate the installed lqcd-master plugin directory strictly inside `codex_home`."""
    ch_resolved = Path(codex_home).resolve()
    candidates: List[Path] = []
    if relpath:
        rp = Path(relpath)
        if rp.is_absolute() or ".." in rp.parts:
            return None
        candidates.append((ch_resolved / rp).resolve())
    else:
        plugins_root = ch_resolved / "plugins"
        if plugins_root.is_dir():
            for pj in sorted(plugins_root.rglob("plugin.json")):
                if pj.parent.name == ".codex-plugin":
                    candidates.append(pj.parent.parent.resolve())

    for cand in candidates:
        try:
            cand.relative_to(ch_resolved)
        except ValueError:
            continue
        pj = cand / ".codex-plugin" / "plugin.json"
        if not pj.is_file():
            continue
        try:
            meta = json.loads(pj.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(meta, dict) and meta.get("name") == "lqcd-master":
            return cand
    return None


def _codex_home_is_clean_and_verified(
    codex_home: Path,
    staged_mp: Path,
    expected_manifest: Dict[str, Any],
    *,
    install_plugin: bool,
) -> bool:
    """Verify an existing content-addressed CODEX_HOME has active config, intact installed plugin payload,
    matching staged marketplace tree, and zero stray skills."""
    mf_path = codex_home / "setup_manifest.json"
    cfg_path = codex_home / "config.toml"
    if not mf_path.is_file() or not cfg_path.is_file():
        return False
    try:
        saved = json.loads(mf_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    if not isinstance(saved, dict):
        return False
    for k, v in expected_manifest.items():
        if saved.get(k) != v:
            return False

    # Verify config.toml has not been overwritten or mutated since setup
    saved_cfg_sha = saved.get("config_toml_sha256")
    cfg_bytes = cfg_path.read_bytes()
    if not isinstance(saved_cfg_sha, str) or hashlib.sha256(cfg_bytes).hexdigest() != saved_cfg_sha:
        return False
    if not _config_toml_has_valid_setup(
        cfg_bytes.decode("utf-8", errors="replace"),
        expected_manifest,
        staged_mp,
        install_plugin=install_plugin,
    ):
        return False

    # Reject any pre-existing/stray user skills injected into codex_home/skills/
    skills_dir = codex_home / "skills"
    if skills_dir.exists() and any(skills_dir.rglob("*")):
        return False

    if install_plugin:
        if not staged_mp.is_dir():
            return False
        if compute_plugin_tree_sha256(staged_mp) != expected_manifest["plugin_sha256"]:
            return False
        # Verify the actually installed plugin inside codex_home exists & matches payload digest!
        inst_rel = saved.get("installed_plugin_relpath")
        if not isinstance(inst_rel, str) or not inst_rel:
            return False
        inst_dir = _locate_installed_plugin_dir(codex_home, relpath=inst_rel)
        if inst_dir is None:
            return False
        if _compute_dir_payload_sha256(inst_dir) != expected_manifest["plugin_payload_sha256"]:
            return False
    return True


def setup_isolated_codex_home(
    bench_root: Path = DEFAULT_BENCH_ROOT,
    *,
    repo_root: Path = REPO_ROOT,
    codex_bin: str = DEFAULT_CODEX_BIN,
    auth_json: Path = Path(DEFAULT_AUTH_JSON),
    model: str = DEFAULT_MODEL,
    reasoning_effort: str = DEFAULT_REASONING_EFFORT,
    openai_base_url: Optional[str] = None,
    model_catalog_json: Optional[str] = None,
    install_plugin: bool = True,
    refresh_plugin: bool = False,
) -> Tuple[Path, Path]:
    """Create a clean, content-addressed BENCH_CODEX_HOME keyed on the staged plugin fingerprint."""
    bench_root = Path(bench_root).resolve()
    resolved_base_url, resolved_catalog = resolve_codex_endpoint_settings(
        openai_base_url=openai_base_url,
        model_catalog_json=model_catalog_json,
    )
    plugin_sha = compute_plugin_tree_sha256(repo_root)
    plugin_payload_sha = _compute_dir_payload_sha256(Path(repo_root) / "plugins" / "lqcd-master")
    rev_tag = plugin_sha[:16]
    codex_home = bench_root / f"codex_home_{rev_tag}"
    fake_home = bench_root / f"fake_home_{rev_tag}"
    staged_mp = bench_root / f"staged_marketplace_{rev_tag}"

    expected_manifest: Dict[str, Any] = {
        "schema_version": 3,
        "plugin_sha256": plugin_sha,
        "plugin_payload_sha256": plugin_payload_sha,
        "install_plugin": bool(install_plugin),
        "staged_marketplace": str(staged_mp),
        "model": model,
        "reasoning_effort": reasoning_effort,
        "openai_base_url": resolved_base_url,
        "model_catalog_json": resolved_catalog,
        "isolation_model": RUNNER_ISOLATION_MODEL,
    }

    needs_rebuild = refresh_plugin or not _codex_home_is_clean_and_verified(
        codex_home, staged_mp, expected_manifest, install_plugin=install_plugin
    )

    if needs_rebuild:
        for d in (codex_home, fake_home, staged_mp):
            if d.exists():
                shutil.rmtree(d, ignore_errors=True)
        codex_home.mkdir(parents=True, exist_ok=True)
        fake_home.mkdir(parents=True, exist_ok=True)
    else:
        # Always keep setup fake_home strictly empty, while PRESERVING verified config.toml & installed plugin!
        if fake_home.exists():
            shutil.rmtree(fake_home, ignore_errors=True)
        fake_home.mkdir(parents=True, exist_ok=True)

    auth_dst = codex_home / "auth.json"
    if auth_dst.is_symlink():
        auth_dst.unlink()
    if Path(auth_json).is_file():
        src_auth = Path(auth_json).resolve()
        if not auth_dst.exists() or auth_dst.resolve() != src_auth:
            shutil.copy2(src_auth, auth_dst)
            try:
                os.chmod(auth_dst, 0o600)
            except Exception:
                pass

    if needs_rebuild:
        config_path = codex_home / "config.toml"
        config_path.write_text(
            render_isolated_config_toml(
                model=model,
                reasoning_effort=reasoning_effort,
                openai_base_url=resolved_base_url,
                model_catalog_json=resolved_catalog,
            ),
            encoding="utf-8",
        )
        manifest_to_write = dict(expected_manifest)

        if install_plugin:
            stage_plugin_only_marketplace(staged_mp, repo_root=repo_root)
            staged_sha = compute_plugin_tree_sha256(staged_mp)
            if staged_sha != plugin_sha:
                raise RuntimeError(
                    f"Staged marketplace fingerprint mismatch: {staged_sha} != {plugin_sha}"
                )
            env = build_sanitized_codex_env(codex_home, fake_home)

            mp_res = subprocess.run(
                [codex_bin, "plugin", "marketplace", "add", str(staged_mp), "--json"],
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            if mp_res.returncode != 0:
                raise RuntimeError(
                    f"Failed to register staged plugin-only marketplace (rc={mp_res.returncode}):\n"
                    f"stdout={mp_res.stdout}\nstderr={mp_res.stderr}"
                )

            add_res = subprocess.run(
                [codex_bin, "plugin", "add", PLUGIN_SPEC, "--json"],
                env=env,
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
            if add_res.returncode != 0:
                raise RuntimeError(
                    f"Failed to install plugin {PLUGIN_SPEC} (rc={add_res.returncode}):\n"
                    f"stdout={add_res.stdout}\nstderr={add_res.stderr}"
                )

            # Locate and verify the installed plugin payload inside codex_home!
            inst_dir: Optional[Path] = None
            try:
                add_info = json.loads(add_res.stdout)
                if isinstance(add_info, dict) and isinstance(add_info.get("installedPath"), str):
                    cand_inst = Path(add_info["installedPath"]).resolve()
                    rel = cand_inst.relative_to(codex_home.resolve()).as_posix()
                    inst_dir = _locate_installed_plugin_dir(codex_home, relpath=rel)
            except Exception:
                inst_dir = None
            if inst_dir is None:
                inst_dir = _locate_installed_plugin_dir(codex_home)
            if inst_dir is None:
                raise RuntimeError(
                    f"Plugin install reported success, but installed plugin directory was not found in {codex_home}"
                )
            inst_payload_sha = _compute_dir_payload_sha256(inst_dir)
            if inst_payload_sha != plugin_payload_sha:
                raise RuntimeError(
                    f"Installed plugin payload digest mismatch: {inst_payload_sha} != {plugin_payload_sha}"
                )
            if not _config_toml_has_valid_setup(
                config_path.read_text(encoding="utf-8", errors="replace"),
                expected_manifest,
                staged_mp,
                install_plugin=True,
            ):
                raise RuntimeError(
                    f"Plugin {PLUGIN_SPEC} registration missing or invalid in {config_path} after install"
                )
            manifest_to_write["installed_plugin_relpath"] = inst_dir.relative_to(codex_home.resolve()).as_posix()

            # Verify repo_root was never recorded anywhere in codex_home config/metadata
            repo_str = str(Path(repo_root).resolve())
            for cfg_f in codex_home.rglob("*"):
                if cfg_f.is_file() and cfg_f.suffix in (".json", ".toml") and cfg_f.name != "auth.json":
                    txt = cfg_f.read_text(encoding="utf-8", errors="replace")
                    if repo_str in txt:
                        raise RuntimeError(
                            f"Isolation violation: repository path {repo_str} leaked into {cfg_f}"
                        )

        manifest_to_write["config_toml_sha256"] = hashlib.sha256(config_path.read_bytes()).hexdigest()
        (codex_home / "setup_manifest.json").write_text(
            json.dumps(manifest_to_write, indent=2), encoding="utf-8"
        )

    return codex_home, fake_home


# ---------------------------------------------------------------------------
# Prompt Builder & Honest JSONL Telemetry Parser (Includes Interrupted Starts)
# ---------------------------------------------------------------------------

def build_task_prompt(
    spec: TaskSpec,
    cfg_num: str = "10000",
    *,
    time_domain: str = "full",
) -> str:
    """Build autonomous self-contained prompt from benchmark task_*.txt without leaking answers."""
    raw_task = spec.prompt_path.read_text(encoding="utf-8").strip()
    extra_lines: List[str] = []
    if spec.category in ("3pt_meson", "3pt_baryon"):
        if time_domain == "full":
            extra_lines.append(
                "- Deliverable time domain: write all 72 time slices `t = 0..71` as 3 columns `t Re Im` "
                "(or 4 columns `t_seq t Re Im` with `t_seq = 8`), plain numeric rows with NO header or `#` comments."
            )
        else:
            extra_lines.append(
                "- Deliverable time domain: write the insertion window `t = 1..7` as 3 columns `t Re Im` "
                "(or 4 columns `t_seq t Re Im`), plain numeric rows with NO header or `#` comments."
            )
    elif spec.category == "2pt_local":
        extra_lines.append(
            "- Deliverable format: write all 72 time slices `t = 0..71` as 3 columns `t Re Im`, no header or `#` comments."
        )
    elif spec.category == "2pt_nonlocal":
        extra_lines.append(
            "- Deliverable format: write all `(z, t)` pairs (`z = 0..10`, `t = 0..71`, 792 rows) as 4 columns `z t Re Im`, no header or `#` comments."
        )
    elif spec.category == "wilson_loop" and spec.task_id == 12:
        extra_lines.append(
            "- Clarification for the 4x4 grid `R in {1,2,3,4}` and `T in {1,2,3,4}`: output all 16 unique `(R, T)` pairs "
            "as 16 lines with 3 whitespace-separated columns `R T value` (no header or `#` comments)."
        )

    extra_block = ("\n" + "\n".join(extra_lines)) if extra_lines else ""
    return (
        f"{raw_task}\n\n"
        "Execution & Deliverable Requirements:\n"
        f"- Target ensemble: C24P29 (use the C24P29 ensemble preset parameters; configuration number is passed as CLI arg, default {cfg_num}).\n"
        "- Write a complete, self-contained PyQUDA Python script named `main.py` in the current working directory.\n"
        f"- `main.py` must accept `sys.argv[1]` as `resource_path` and `sys.argv[2]` as `cfg_num` (e.g., `mpirun -n 4 python3 main.py ~/.cache {cfg_num}`).\n"
        "- Write exactly ONE deliverable `.txt` output file from MPI rank 0 ONLY (`if core.getMPIRank() == 0:`), with no header or comment lines.\n"
        f"- Also write a valid Slurm submission script `submit.sh` in the current working directory matching the ensemble MPI process grid (`nodes=1`, `ntasks-per-node=4`, `mpirun -n 4 python3 main.py ~/.cache {cfg_num}`).{extra_block}\n"
        "- All physics parameters are fully specified above; do NOT stop to ask clarifying questions. Generate, statically verify, and finalize `main.py` and `submit.sh` directly.\n"
    )


def _item_indicates_failure(item: Dict[str, Any]) -> Tuple[bool, Optional[str]]:
    """Determine whether a completed Codex tool/MCP item failed or returned an error payload."""
    status = str(item.get("status", "")).lower()
    if status in ("failed", "error", "errored", "declined", "rejected", "cancelled", "timeout"):
        err_msg = item.get("error") or item.get("message") or f"status={status}"
        return True, str(err_msg)[:200]
    if item.get("error"):
        return True, str(item["error"])[:200]
    exit_code = item.get("exit_code")
    if isinstance(exit_code, int) and exit_code != 0:
        return True, f"exit_code={exit_code}"

    result = item.get("result")
    if isinstance(result, dict):
        if result.get("isError") is True or result.get("ok") is False:
            return True, str(result.get("error") or "isError=true")[:200]
        content = result.get("content")
        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and isinstance(block.get("text"), str):
                    txt = block["text"].strip()
                    if txt.startswith("{"):
                        try:
                            parsed = json.loads(txt)
                            if isinstance(parsed, dict) and parsed.get("ok") is False:
                                return True, str(parsed.get("error") or "ok=false")[:200]
                        except Exception:
                            pass
    return False, None


def _extract_item_name_and_mcp(item: Dict[str, Any]) -> Optional[Tuple[str, bool]]:
    itype = str(item.get("type", ""))
    if itype not in ("mcp_tool_call", "function_call", "command_execution", "tool_call"):
        return None
    name = item.get("tool") or item.get("name") or item.get("server") or itype
    if item.get("server") and item.get("tool"):
        name = f"mcp__{item['server']}__{item['tool']}"
    name_str = str(name)
    is_mcp = itype == "mcp_tool_call" or name_str.startswith("mcp__")
    return name_str, is_mcp


def parse_codex_jsonl(jsonl_text: str) -> Dict[str, Any]:
    """Extract structured telemetry separating attempted, succeeded, failed, and interrupted tool/MCP calls."""
    tool_calls_attempted: List[str] = []
    tool_calls_succeeded: List[str] = []
    tool_calls_failed: List[str] = []
    tool_calls_interrupted: List[str] = []
    mcp_calls_attempted: List[str] = []
    mcp_calls_succeeded: List[str] = []
    mcp_calls_failed: List[str] = []
    mcp_calls_interrupted: List[str] = []
    pending_started: Dict[str, Tuple[str, bool]] = {}
    anon_seq = 0
    turns = 0
    web_search_count = 0
    input_tokens = 0
    cached_input_tokens = 0
    output_tokens = 0
    reasoning_tokens = 0
    errors: List[str] = []

    for line in jsonl_text.splitlines():
        s = line.strip()
        if not s or not s.startswith("{"):
            continue
        try:
            ev = json.loads(s)
        except json.JSONDecodeError:
            continue

        ev_type = str(ev.get("type", ""))
        if ev_type == "turn.started":
            turns += 1
        elif ev_type == "turn.completed":
            usage = ev.get("usage") or {}
            input_tokens += int(usage.get("input_tokens", 0) or 0)
            cached_input_tokens += int(usage.get("cached_input_tokens", 0) or 0)
            output_tokens += int(usage.get("output_tokens", 0) or 0)
            reasoning_tokens += int(
                usage.get("reasoning_output_tokens", 0) or usage.get("reasoning_tokens", 0) or 0
            )
        elif ev_type == "item.started":
            item = ev.get("item") or {}
            info = _extract_item_name_and_mcp(item)
            if info is not None:
                name_str, is_mcp = info
                item_id = item.get("id")
                if item_id is None:
                    anon_seq += 1
                    item_key = f"__anon_{anon_seq}"
                else:
                    item_key = str(item_id)
                pending_started[item_key] = (name_str, is_mcp)
        elif ev_type == "item.completed":
            item = ev.get("item") or {}
            if str(item.get("type", "")).lower() == "web_search":
                web_search_count += 1
            info = _extract_item_name_and_mcp(item)
            if info is not None:
                name_str, is_mcp = info
                item_id = item.get("id")
                if item_id is not None:
                    pending_started.pop(str(item_id), None)
                else:
                    # Reconcile oldest matching anonymous started entry if present
                    for k, (pname, pmcp) in list(pending_started.items()):
                        if k.startswith("__anon_") and pname == name_str and pmcp == is_mcp:
                            pending_started.pop(k, None)
                            break

                failed, err_detail = _item_indicates_failure(item)
                tool_calls_attempted.append(name_str)
                if failed:
                    tool_calls_failed.append(name_str)
                    if err_detail:
                        errors.append(f"{name_str}: {err_detail}")
                else:
                    tool_calls_succeeded.append(name_str)

                if is_mcp:
                    mcp_calls_attempted.append(name_str)
                    if failed:
                        mcp_calls_failed.append(name_str)
                    else:
                        mcp_calls_succeeded.append(name_str)
        elif ev_type in ("error", "turn.failed"):
            msg = ev.get("message") or (ev.get("error") or {}).get("message") or str(ev)
            errors.append(str(msg)[:300])

    # Any started call without a matching completion is counted as attempted + interrupted (P2 #1)!
    for name_str, is_mcp in pending_started.values():
        tool_calls_attempted.append(name_str)
        tool_calls_interrupted.append(name_str)
        if is_mcp:
            mcp_calls_attempted.append(name_str)
            mcp_calls_interrupted.append(name_str)

    return {
        "turns": turns,
        "tool_call_count": len(tool_calls_attempted),
        "tool_calls_attempted": tool_calls_attempted,
        "tool_calls_succeeded": tool_calls_succeeded,
        "tool_calls_failed": tool_calls_failed,
        "tool_calls_interrupted": tool_calls_interrupted,
        "mcp_call_count": len(mcp_calls_attempted),
        "mcp_calls_attempted": mcp_calls_attempted,
        "mcp_calls_succeeded": mcp_calls_succeeded,
        "mcp_calls_failed": mcp_calls_failed,
        "mcp_calls_interrupted": mcp_calls_interrupted,
        "mcp_success_count": len(mcp_calls_succeeded),
        "mcp_failure_count": len(mcp_calls_failed),
        "mcp_interrupted_count": len(mcp_calls_interrupted),
        "web_search_count": web_search_count,
        "input_tokens": input_tokens,
        "cached_input_tokens": cached_input_tokens,
        "output_tokens": output_tokens,
        "reasoning_tokens": reasoning_tokens,
        "errors": errors,
    }


def _find_contractual_python_script(task_workdir: Path) -> Optional[Path]:
    main_py = task_workdir / "main.py"
    return main_py if main_py.is_file() else None


def _find_contractual_slurm_script(task_workdir: Path) -> Optional[Path]:
    """Contract requires exact `submit.sh` (P1 #1 — never silently accept `submit_test.sh`)."""
    submit_sh = task_workdir / "submit.sh"
    return submit_sh if submit_sh.is_file() else None


# ---------------------------------------------------------------------------
# Single-Task Codex Execution + Strict Contractual Grading & Immutable Provenance
# ---------------------------------------------------------------------------

def build_codex_exec_command(
    *,
    task_workdir: Path,
    last_message_path: Optional[Path] = None,
    prompt: str,
    codex_bin: str = DEFAULT_CODEX_BIN,
    model: str = DEFAULT_MODEL,
    reasoning_effort: str = DEFAULT_REASONING_EFFORT,
) -> List[str]:
    out_msg = last_message_path or (task_workdir / "codex_last_message.txt")
    return [
        codex_bin,
        "exec",
        "--ephemeral",
        "--skip-git-repo-check",
        "--dangerously-bypass-hook-trust",
        "--json",
        "-C",
        str(task_workdir),
        "-m",
        model,
        "-c",
        f'model_reasoning_effort="{reasoning_effort}"',
        "-c",
        'approval_policy="never"',
        "-c",
        'web_search="disabled"',
        "-s",
        "workspace-write",
        "-o",
        str(out_msg),
        prompt,
    ]


def _compute_generation_fingerprint(
    *,
    prompt: str,
    model: str,
    reasoning_effort: str,
    cfg_num: str,
    plugin_sha256: str,
) -> Dict[str, str]:
    return {
        "model": model,
        "reasoning_effort": reasoning_effort,
        "cfg_num": str(cfg_num),
        "plugin_sha256": plugin_sha256,
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
    }


def _compute_grading_fingerprint(
    spec: TaskSpec,
    *,
    cfg_num: str,
    time_domain: str,
    ref_dir: Path,
    mass_shift: float = DEFAULT_MASS_SHIFT,
) -> Dict[str, Any]:
    mf_path = Path(ref_dir) / spec.category / _manifest_filename(str(cfg_num))
    ref_mf_sha = hashlib.sha256(mf_path.read_bytes()).hexdigest() if mf_path.is_file() else "missing"
    return {
        "grader_sha256": compute_grader_fingerprint(),
        "mock_pyquda_sha256": compute_mock_pyquda_fingerprint(),
        "ref_manifest_sha256": ref_mf_sha,
        "cfg_num": str(cfg_num),
        "time_domain": time_domain,
        "mass_shift": float(mass_shift),
    }


def _validate_prior_generation_provenance(prev: Any) -> Tuple[bool, str, Dict[str, Any]]:
    """Strictly validate typed generation provenance fields (never `bool('false')`!)."""
    if not isinstance(prev, dict) or not prev:
        return False, "missing_generation_provenance", {}
    raw_ok = prev.get("codex_ok")
    raw_rc = prev.get("codex_rc")
    raw_to = prev.get("codex_timed_out", False)
    if not isinstance(raw_ok, bool):
        return False, f"invalid_generation_provenance: codex_ok must be bool, got {type(raw_ok).__name__}", {}
    if isinstance(raw_rc, bool) or not isinstance(raw_rc, int):
        return False, f"invalid_generation_provenance: codex_rc must be int, got {type(raw_rc).__name__}", {}
    if not isinstance(raw_to, bool):
        return False, f"invalid_generation_provenance: codex_timed_out must be bool, got {type(raw_to).__name__}", {}
    if raw_to and raw_ok:
        return False, "invalid_generation_provenance: codex_timed_out=True inconsistent with codex_ok=True", {}
    if raw_ok != (raw_rc == 0):
        return False, f"invalid_generation_provenance: codex_ok={raw_ok} inconsistent with codex_rc={raw_rc}", {}
    if raw_ok:
        for hash_key in ("candidate_sha256", "slurm_sha256"):
            if hash_key not in prev:
                return False, f"invalid_generation_provenance: missing required artifact provenance field {hash_key!r}", {}
            hv = prev.get(hash_key)
            if hv is not None and (not isinstance(hv, str) or not hv.strip()):
                return False, f"invalid_generation_provenance: {hash_key!r} must be None or non-empty str, got {hv!r}", {}
    return True, "ok", prev


def _assert_outside_repo(path: Path) -> None:
    resolved = path.resolve()
    repo_resolved = REPO_ROOT.resolve()
    try:
        resolved.relative_to(repo_resolved)
    except ValueError:
        return
    raise ValueError(
        f"Refusing to run benchmark task inside repository root ({resolved}); "
        "pass an isolated --output-dir outside LQCD_Master so Codex has zero access to benchmark/ or experiments/."
    )


def run_and_grade_single_task(
    spec: TaskSpec,
    *,
    output_dir: Path,
    codex_home: Optional[Path],
    fake_home: Optional[Path],
    ref_dir: Path = DEFAULT_REF_DIR,
    cache_dir: Optional[Path] = DEFAULT_CACHE_DIR,
    codex_bin: str = DEFAULT_CODEX_BIN,
    model: str = DEFAULT_MODEL,
    reasoning_effort: str = DEFAULT_REASONING_EFFORT,
    codex_timeout: float = 600.0,
    grade_timeout: float = 180.0,
    cfg_num: str = "10000",
    time_domain: str = "full",
    resume: bool = False,
    grade_only: bool = False,
    dry_run: bool = False,
    plugin_sha256: Optional[str] = None,
    mass_shift: float = DEFAULT_MASS_SHIFT,
) -> Dict[str, Any]:
    output_dir = Path(output_dir).resolve()
    _assert_outside_repo(output_dir)

    meta_dir = output_dir / "meta" / spec.category / f"task_{spec.task_id}"
    ws_parent = output_dir / "workspaces" / spec.category / f"task_{spec.task_id}"
    meta_dir.mkdir(parents=True, exist_ok=True)
    result_file = meta_dir / "task_result.json"

    prompt = build_task_prompt(spec, cfg_num=str(cfg_num), time_domain=time_domain)
    plug_hash = plugin_sha256 or compute_plugin_tree_sha256(REPO_ROOT)
    gen_fp = _compute_generation_fingerprint(
        prompt=prompt,
        model=model,
        reasoning_effort=reasoning_effort,
        cfg_num=str(cfg_num),
        plugin_sha256=plug_hash,
    )
    grade_fp = _compute_grading_fingerprint(
        spec,
        cfg_num=str(cfg_num),
        time_domain=time_domain,
        ref_dir=ref_dir,
        mass_shift=mass_shift,
    )

    if resume and result_file.exists() and not grade_only and not dry_run:
        try:
            prev_raw = json.loads(result_file.read_text(encoding="utf-8"))
            prov_ok, _, prev = _validate_prior_generation_provenance(prev_raw)
            prev_ws = Path(prev.get("task_workdir", "")) if (prov_ok and prev.get("task_workdir")) else None
            prev_main = (prev_ws / "main.py") if prev_ws else None
            prev_slurm = (prev_ws / "submit.sh") if prev_ws else None
            # Resume MUST verify BOTH main.py AND submit.sh hashes, plus BOTH generation & grading fingerprints (P0 #3)!
            main_matches = (
                prev_main is not None
                and prev_main.is_file()
                and isinstance(prev.get("candidate_sha256"), str)
                and hashlib.sha256(prev_main.read_bytes()).hexdigest() == prev.get("candidate_sha256")
            )
            slurm_matches = (
                prev_slurm is not None
                and prev_slurm.is_file()
                and isinstance(prev.get("slurm_sha256"), str)
                and hashlib.sha256(prev_slurm.read_bytes()).hexdigest() == prev.get("slurm_sha256")
            )
            if (
                prov_ok
                and prev.get("generation_fingerprint") == gen_fp
                and prev.get("grading_fingerprint") == grade_fp
                and prev.get("codex_ok") is True
                and prev.get("status") in ("EXACT", "SIGN_FLIP")
                and main_matches
                and slurm_matches
            ):
                return prev
        except Exception:
            pass

    if dry_run:
        attempt_ws = ws_parent / "attempt_dry_run"
        cmd = build_codex_exec_command(
            task_workdir=attempt_ws,
            last_message_path=meta_dir / "codex_last_message.txt",
            prompt=prompt,
            codex_bin=codex_bin,
            model=model,
            reasoning_effort=reasoning_effort,
        )
        return {
            "category": spec.category,
            "task_id": spec.task_id,
            "label": spec.label,
            "cfg_num": str(cfg_num),
            "status": "DRY_RUN",
            "reason": "dry_run",
            "task_workdir": str(attempt_ws),
            "meta_dir": str(meta_dir),
            "isolation_model": RUNNER_ISOLATION_MODEL,
            "command_preview": cmd[:-1] + ["<TASK_PROMPT>"],
        }

    (meta_dir / "prompt.txt").write_text(prompt, encoding="utf-8")

    codex_ok = False
    codex_rc = -1
    codex_wall = 0.0
    codex_timed_out = False
    telemetry: Dict[str, Any] = {}
    provenance_error: Optional[str] = None
    effective_gen_fp: Dict[str, Any] = gen_fp
    recorded_cand_sha: Optional[str] = None
    recorded_slurm_sha: Optional[str] = None
    task_workdir: Path

    if not grade_only:
        assert codex_home is not None
        attempt_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f") + f"_p{os.getpid()}"
        task_workdir = ws_parent / f"attempt_{attempt_id}"
        task_workdir.mkdir(parents=True, exist_ok=False)
        attempt_fake_home = meta_dir / f"empty_home_{attempt_id}"
        attempt_fake_home.mkdir(parents=True, exist_ok=False)
        attempt_tmp = meta_dir / f"tmp_{attempt_id}"
        attempt_tmp.mkdir(parents=True, exist_ok=False)

        cmd = build_codex_exec_command(
            task_workdir=task_workdir,
            last_message_path=meta_dir / "codex_last_message.txt",
            prompt=prompt,
            codex_bin=codex_bin,
            model=model,
            reasoning_effort=reasoning_effort,
        )
        env = build_sanitized_codex_env(codex_home, attempt_fake_home, tmpdir=attempt_tmp)

        t0 = time.perf_counter()
        proc: Optional[subprocess.Popen] = None
        pgid: Optional[int] = None
        out_col: Optional[_BoundedStreamCollector] = None
        err_col: Optional[_BoundedStreamCollector] = None
        try:
            proc = subprocess.Popen(
                cmd,
                cwd=str(task_workdir),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,
            )
            pgid = proc.pid
            out_col = _BoundedStreamCollector(proc.stdout, MAX_CODEX_JSONL_BYTES)
            err_col = _BoundedStreamCollector(proc.stderr, MAX_RANK_LOG_BYTES)
            try:
                proc.wait(timeout=codex_timeout)
                codex_rc = int(proc.returncode if proc.returncode is not None else -1)
                codex_ok = codex_rc == 0
            except subprocess.TimeoutExpired:
                codex_rc = -124
                codex_ok = False
                codex_timed_out = True
                _kill_pgid(pgid, proc)
                try:
                    proc.wait(timeout=5.0)
                except Exception:
                    pass
            # Unconditionally kill any surviving descendants even if group leader exited (P1 #8)
            _kill_pgid(pgid, proc)

            out_s = out_col.join_text()
            err_s = err_col.join_text()
            (meta_dir / "codex_events.jsonl").write_text(out_s, encoding="utf-8")
            (meta_dir / "codex_stderr.log").write_text(
                err_s + ("\n[TIMEOUT]\n" if codex_timed_out else ""),
                encoding="utf-8",
            )
            telemetry = parse_codex_jsonl(out_s)
            if codex_timed_out:
                telemetry.setdefault("errors", []).append(f"codex_timeout ({codex_timeout}s)")
        finally:
            if pgid is not None:
                _kill_pgid(pgid, proc)
            if proc is not None and proc.poll() is None:
                try:
                    proc.wait(timeout=2.0)
                except Exception:
                    pass
            shutil.rmtree(attempt_fake_home, ignore_errors=True)
            shutil.rmtree(attempt_tmp, ignore_errors=True)
        codex_wall = time.perf_counter() - t0
    else:
        # Preserve IMMUTABLE generation provenance on --grade-only (P0 #3)!
        prev_loaded: Any = None
        legacy_ws = output_dir / "tasks" / spec.category / f"task_{spec.task_id}"
        for cand_res in (result_file, legacy_ws / "task_result.json"):
            if cand_res.is_file():
                try:
                    prev_loaded = json.loads(cand_res.read_text(encoding="utf-8"))
                    break
                except Exception:
                    prev_loaded = None

        prov_valid, prov_err, prev = _validate_prior_generation_provenance(prev_loaded)
        if not prov_valid:
            provenance_error = prov_err
            codex_ok = False
            effective_gen_fp = {"provenance": "missing_or_invalid"}
            task_workdir = legacy_ws
        else:
            codex_ok = prev["codex_ok"]
            codex_rc = prev["codex_rc"]
            codex_timed_out = prev.get("codex_timed_out", False)
            codex_wall = float(prev.get("codex_wall_seconds", 0.0) or 0.0)
            # Retain ORIGINAL generation fingerprint intact — NEVER overwrite with current CLI model!
            orig_gen_fp = prev.get("generation_fingerprint") or prev.get("fingerprint")
            if isinstance(orig_gen_fp, dict):
                effective_gen_fp = dict(orig_gen_fp)
            else:
                effective_gen_fp = {"provenance": "unrecorded_legacy"}
            recorded_cand_sha = prev["candidate_sha256"] if "candidate_sha256" in prev else None
            recorded_slurm_sha = prev["slurm_sha256"] if "slurm_sha256" in prev else None
            prev_ws_str = prev.get("task_workdir")
            if isinstance(prev_ws_str, str) and Path(prev_ws_str).is_dir():
                task_workdir = Path(prev_ws_str)
            else:
                task_workdir = legacy_ws

            ev_file = meta_dir / "codex_events.jsonl"
            if not ev_file.exists():
                ev_file = task_workdir / "codex_events.jsonl"
            if ev_file.exists():
                telemetry = parse_codex_jsonl(ev_file.read_text(encoding="utf-8", errors="replace"))
            elif isinstance(prev.get("telemetry"), dict):
                telemetry = prev["telemetry"]

    # Gate grading strictly on valid, completed generation provenance (P0 #3 & P0 #7)!
    if provenance_error is not None or not codex_ok:
        if provenance_error is not None:
            fail_reason = provenance_error
        elif codex_timed_out:
            fail_reason = "codex_timeout"
        else:
            fail_reason = f"codex_generation_failed (rc={codex_rc})"
        record: Dict[str, Any] = {
            "category": spec.category,
            "task_id": spec.task_id,
            "label": spec.label,
            "cfg_num": str(cfg_num),
            "status": "FAILURE",
            "reason": fail_reason,
            "max_rel_err": None,
            "max_abs_err": None,
            "machine_exact": False,
            "wall_seconds": 0.0,
            "codex_ok": False,
            "codex_rc": codex_rc,
            "codex_timed_out": codex_timed_out,
            "codex_wall_seconds": round(codex_wall, 2),
            "telemetry": telemetry,
            "generation_fingerprint": effective_gen_fp,
            "grading_fingerprint": grade_fp,
            "candidate_sha256": recorded_cand_sha,
            "slurm_sha256": recorded_slurm_sha,
            "isolation_model": RUNNER_ISOLATION_MODEL,
            "task_workdir": str(task_workdir),
            "meta_dir": str(meta_dir),
        }
    else:
        py_script = _find_contractual_python_script(task_workdir)
        slurm_script = _find_contractual_slurm_script(task_workdir)
        cand_sha = hashlib.sha256(py_script.read_bytes()).hexdigest() if py_script is not None else None
        slurm_sha = hashlib.sha256(slurm_script.read_bytes()).hexdigest() if slurm_script is not None else None

        # On --grade-only, refuse to grade if main.py or submit.sh was added, deleted, or modified
        # after generation (including missing-to-present transitions when recorded hash is None)!
        tamper_err: Optional[str] = None
        if grade_only:
            if cand_sha != recorded_cand_sha:
                tamper_err = (
                    f"provenance_hash_mismatch: main.py hash ({cand_sha}) != recorded generation hash ({recorded_cand_sha})"
                )
            elif slurm_sha != recorded_slurm_sha:
                tamper_err = (
                    f"provenance_hash_mismatch: submit.sh hash ({slurm_sha}) != recorded generation hash ({recorded_slurm_sha})"
                )

        if tamper_err is not None:
            record = {
                "category": spec.category,
                "task_id": spec.task_id,
                "label": spec.label,
                "cfg_num": str(cfg_num),
                "status": "FAILURE",
                "reason": tamper_err,
                "max_rel_err": None,
                "max_abs_err": None,
                "machine_exact": False,
                "wall_seconds": 0.0,
                "codex_ok": True,
                "codex_rc": codex_rc,
                "codex_timed_out": False,
                "codex_wall_seconds": round(codex_wall, 2),
                "telemetry": telemetry,
                "generation_fingerprint": effective_gen_fp,
                "grading_fingerprint": grade_fp,
                "candidate_sha256": recorded_cand_sha,
                "slurm_sha256": recorded_slurm_sha,
                "isolation_model": RUNNER_ISOLATION_MODEL,
                "task_workdir": str(task_workdir),
                "meta_dir": str(meta_dir),
            }
        elif py_script is None:
            record = {
                "category": spec.category,
                "task_id": spec.task_id,
                "label": spec.label,
                "cfg_num": str(cfg_num),
                "status": "FAILURE",
                "reason": "contract_failure: required deliverable 'main.py' was not generated",
                "max_rel_err": None,
                "max_abs_err": None,
                "machine_exact": False,
                "wall_seconds": 0.0,
                "codex_ok": True,
                "codex_rc": codex_rc,
                "codex_timed_out": False,
                "codex_wall_seconds": round(codex_wall, 2),
                "telemetry": telemetry,
                "generation_fingerprint": effective_gen_fp,
                "grading_fingerprint": grade_fp,
                "candidate_sha256": recorded_cand_sha if grade_only else None,
                "slurm_sha256": recorded_slurm_sha if grade_only else slurm_sha,
                "isolation_model": RUNNER_ISOLATION_MODEL,
                "task_workdir": str(task_workdir),
                "meta_dir": str(meta_dir),
            }
        else:
            grade_res = grade_task(
                spec.category,
                spec.task_id,
                py_script,
                slurm_path=slurm_script,
                ref_dir=ref_dir,
                cfg_num=str(cfg_num),
                cache_dir=cache_dir,
                timeout=grade_timeout,
                time_domain=time_domain,
                require_main_py=True,
                require_slurm=True,
                strict_schema=True,
                verify_manifest=True,
                mass_shift=mass_shift,
            )
            record = {
                **grade_res,
                "codex_ok": True,
                "codex_rc": codex_rc,
                "codex_timed_out": False,
                "codex_wall_seconds": round(codex_wall, 2),
                "telemetry": telemetry,
                "generation_fingerprint": effective_gen_fp,
                "grading_fingerprint": grade_fp,
                "candidate_sha256": recorded_cand_sha if grade_only else cand_sha,
                "slurm_sha256": recorded_slurm_sha if grade_only else slurm_sha,
                "isolation_model": RUNNER_ISOLATION_MODEL,
                "task_workdir": str(task_workdir),
                "meta_dir": str(meta_dir),
            }

    result_file.write_text(
        json.dumps(_sanitize_json(record), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return record


# ---------------------------------------------------------------------------
# Task Selection (Reject Duplicates!) & Main CLI
# ---------------------------------------------------------------------------

def select_tasks(
    categories: Optional[Sequence[str]] = None,
    tasks_filter: Optional[Sequence[str]] = None,
    *,
    cfg_num: str = "10000",
) -> List[TaskSpec]:
    catalog = build_task_catalog(str(cfg_num))
    cats = list(dict.fromkeys(categories)) if categories else list(CATEGORIES)
    if tasks_filter:
        selected: List[TaskSpec] = []
        seen: set = set()
        for token in tasks_filter:
            if ":" in token:
                c, tid_s = token.split(":", 1)
                key = (c.strip(), int(tid_s.strip()))
            else:
                if len(cats) != 1:
                    raise ValueError(
                        f"Numeric task id {token!r} requires a single --categories value (or use cat:id)"
                    )
                key = (cats[0], int(token))
            if key in seen:
                raise ValueError(f"Duplicate task selection detected: {key[0]}:{key[1]}")
            seen.add(key)
            selected.append(catalog[key])
        return selected

    ordered: List[TaskSpec] = []
    for cat in cats:
        cat_specs = sorted(
            (spec for (c, _), spec in catalog.items() if c == cat),
            key=lambda s: s.task_id,
        )
        ordered.extend(cat_specs)
    return ordered


def _make_exception_record(spec: TaskSpec, cfg_num: str, exc: BaseException) -> Dict[str, Any]:
    return {
        "category": spec.category,
        "task_id": spec.task_id,
        "label": spec.label,
        "cfg_num": str(cfg_num),
        "status": "FAILURE",
        "reason": f"runner_exception: {type(exc).__name__}: {exc}",
        "max_rel_err": None,
        "max_abs_err": None,
        "machine_exact": False,
        "wall_seconds": 0.0,
        "codex_ok": False,
        "codex_rc": -1,
        "codex_timed_out": False,
        "codex_wall_seconds": 0.0,
        "isolation_model": RUNNER_ISOLATION_MODEL,
    }


def _derive_report_attribution(
    results: Sequence[Dict[str, Any]],
    cli_model: str,
    cli_effort: str,
    *,
    grade_only: bool,
) -> Tuple[str, str]:
    """Derive summary report `(title, backbone)` honestly from saved generation fingerprints on `--grade-only`."""
    if not grade_only:
        backbone = f"{cli_model} ({cli_effort})"
        return f"LQCD Master × {backbone} 实验汇总", backbone

    seen_labels: List[str] = []
    for r in results:
        fp = r.get("generation_fingerprint")
        lbl = "unknown"
        if isinstance(fp, dict):
            m = fp.get("model")
            e = fp.get("reasoning_effort")
            if isinstance(m, str) and m.strip():
                lbl = f"{m.strip()} ({e.strip()})" if isinstance(e, str) and e.strip() else m.strip()
        if lbl not in seen_labels:
            seen_labels.append(lbl)

    if len(seen_labels) == 1:
        if seen_labels[0] == "unknown":
            backbone = "unknown (unrecorded generation provenance)"
            return "LQCD Master × unknown 实验汇总 (grade-only)", backbone
        backbone = seen_labels[0]
        return f"LQCD Master × {backbone} 实验汇总 (grade-only)", backbone
    if len(seen_labels) > 1:
        backbone = "mixed: " + ", ".join(seen_labels)
        return f"LQCD Master × {backbone} 实验汇总 (grade-only)", backbone
    backbone = "unknown (unrecorded generation provenance)"
    return "LQCD Master × unknown 实验汇总 (grade-only)", backbone


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run & grade 70-task LQCD benchmark using isolated Codex CLI."
    )
    parser.add_argument("--categories", nargs="*", choices=CATEGORIES, default=None)
    parser.add_argument(
        "--tasks",
        nargs="*",
        default=None,
        help="Optional task filters, e.g. 2pt_local:1 3pt_baryon:8 (duplicates rejected)",
    )
    parser.add_argument("--cfg-num", type=str, default="10000")
    parser.add_argument("--time-domain", choices=("full", "window"), default="full")
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--grade-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--refresh-plugin", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--bench-root", type=Path, default=DEFAULT_BENCH_ROOT)
    parser.add_argument("--ref-dir", type=Path, default=DEFAULT_REF_DIR)
    parser.add_argument("--codex-bin", type=str, default=DEFAULT_CODEX_BIN)
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--reasoning-effort", type=str, default=DEFAULT_REASONING_EFFORT)
    parser.add_argument("--openai-base-url", type=str, default=None)
    parser.add_argument("--model-catalog-json", type=str, default=None)
    parser.add_argument("--codex-timeout", type=float, default=600.0)
    parser.add_argument("--grade-timeout", type=float, default=180.0)
    args = parser.parse_args(argv)

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f") + f"_p{os.getpid()}"
    bench_root = Path(args.bench_root).resolve()
    output_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir
        else (bench_root / "runs" / run_id).resolve()
    )
    _assert_outside_repo(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    specs = select_tasks(args.categories, args.tasks, cfg_num=args.cfg_num)
    print(f"[run_benchmark] Selected {len(specs)} tasks (cfg={args.cfg_num}) -> {output_dir}")

    if not args.dry_run:
        needed_cats = sorted({s.category for s in specs})
        generate_mock_references(
            ref_dir=args.ref_dir,
            categories=needed_cats,
            cfg_num=args.cfg_num,
            force=False,
        )

    codex_home: Optional[Path] = None
    fake_home: Optional[Path] = None
    plug_sha = compute_plugin_tree_sha256(REPO_ROOT)

    if not args.grade_only and not args.dry_run:
        preflight_codex_prerequisites(
            codex_bin=args.codex_bin,
            model_catalog_json=args.model_catalog_json,
        )
        codex_home, fake_home = setup_isolated_codex_home(
            bench_root=bench_root,
            codex_bin=args.codex_bin,
            model=args.model,
            reasoning_effort=args.reasoning_effort,
            openai_base_url=args.openai_base_url,
            model_catalog_json=args.model_catalog_json,
            install_plugin=True,
            refresh_plugin=args.refresh_plugin,
        )
        print(f"[run_benchmark] Isolated CODEX_HOME={codex_home}, FAKE_HOME={fake_home}")

    results: List[Dict[str, Any]] = []
    if args.concurrency <= 1 or args.dry_run:
        for spec in specs:
            try:
                r = run_and_grade_single_task(
                    spec,
                    output_dir=output_dir,
                    codex_home=codex_home,
                    fake_home=fake_home,
                    ref_dir=args.ref_dir,
                    codex_bin=args.codex_bin,
                    model=args.model,
                    reasoning_effort=args.reasoning_effort,
                    codex_timeout=args.codex_timeout,
                    grade_timeout=args.grade_timeout,
                    cfg_num=args.cfg_num,
                    time_domain=args.time_domain,
                    resume=args.resume,
                    grade_only=args.grade_only,
                    dry_run=args.dry_run,
                    plugin_sha256=plug_sha,
                )
            except Exception as exc:
                r = _make_exception_record(spec, args.cfg_num, exc)
            results.append(r)
            print(f"  [{spec.category}/task_{spec.task_id}] -> {r['status']} ({r.get('reason', '')})")
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            futs = {
                pool.submit(
                    run_and_grade_single_task,
                    spec,
                    output_dir=output_dir,
                    codex_home=codex_home,
                    fake_home=fake_home,
                    ref_dir=args.ref_dir,
                    codex_bin=args.codex_bin,
                    model=args.model,
                    reasoning_effort=args.reasoning_effort,
                    codex_timeout=args.codex_timeout,
                    grade_timeout=args.grade_timeout,
                    cfg_num=args.cfg_num,
                    time_domain=args.time_domain,
                    resume=args.resume,
                    grade_only=args.grade_only,
                    dry_run=False,
                    plugin_sha256=plug_sha,
                ): spec
                for spec in specs
            }
            for fut in concurrent.futures.as_completed(futs):
                spec = futs[fut]
                try:
                    r = fut.result()
                except Exception as exc:
                    r = _make_exception_record(spec, args.cfg_num, exc)
                results.append(r)
                print(f"  [{spec.category}/task_{spec.task_id}] -> {r['status']} ({r.get('reason', '')})")

    cat_order = {c: i for i, c in enumerate(CATEGORIES)}
    results.sort(key=lambda r: (cat_order.get(r["category"], 99), int(r["task_id"])))

    if not args.dry_run:
        report_title, report_backbone = _derive_report_attribution(
            results,
            args.model,
            args.reasoning_effort,
            grade_only=args.grade_only,
        )
        res_json, sum_md = write_summary_report(
            results,
            output_dir,
            title=report_title,
            backbone=report_backbone,
            endpoint="codex-cli",
            run_id=run_id,
        )
        print(f"[run_benchmark] Wrote {res_json} and {sum_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
