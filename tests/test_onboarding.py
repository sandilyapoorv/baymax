"""Tests for Baymax ♥ public release onboarding, speed estimator, branding & repo hygiene."""

from __future__ import annotations

import io
from pathlib import Path

from rich.console import Console

from local_ai.app import SLASH_COMMAND_SPECS, SLASH_COMMANDS
from local_ai.memory import BAYMAX_SYSTEM_PROMPT, build_system_prompt
from local_ai.onboarding import (
    BAYMAX_CREATOR_TAG,
    HostHardware,
    UserProfile,
    detect_host_hardware,
    estimate_model_speeds,
    load_user_profile,
    render_hardware_and_speed_table,
    run_onboarding_wizard,
)


def _fake_hw(ram_gib: float, isa: str = "AVX-VNNI", p_cores: int = 4, gpu_vram: float = 0.0) -> HostHardware:
    return HostHardware(
        os_label="Linux 6.x",
        cpu_label="Test CPU",
        cores=p_cores * 2,
        p_cores=p_cores,
        e_cores=0,
        isa_label=isa,
        ram_total_gib=ram_gib,
        ram_avail_gib=ram_gib * 0.75,
        disk_free_gib=100.0,
        gpu_label=f"Test GPU ({gpu_vram:.1f} GiB VRAM)" if gpu_vram else "None (CPU)",
        gpu_vram_gib=gpu_vram,
        dev_tools={"python3": True, "git": True},
    )


def test_speed_estimator_recommends_tier_by_ram_and_scales_with_gpu() -> None:
    est_8g = estimate_model_speeds(_fake_hw(8.0))
    rec_8g = [e for e in est_8g if e.recommended]
    assert len(rec_8g) == 1 and rec_8g[0].tier == "baymax-micro-4b"
    assert not next(e for e in est_8g if e.tier == "baymax-pro-35b").fits

    est_16g = estimate_model_speeds(_fake_hw(16.0, isa="AVX-VNNI", p_cores=4))
    rec_16g = [e for e in est_16g if e.recommended]
    assert len(rec_16g) == 1 and rec_16g[0].tier == "baymax-pro-35b"
    assert all(e.decode_tok_s[1] > e.decode_tok_s[0] > 0 for e in est_16g if e.tier != "custom-endpoint")

    est_gpu = estimate_model_speeds(_fake_hw(32.0, isa="AVX-512", p_cores=8, gpu_vram=24.0))
    p_cpu = next(e for e in est_16g if e.tier == "baymax-balanced-9b").decode_tok_s[0]
    p_gpu = next(e for e in est_gpu if e.tier == "baymax-balanced-9b").decode_tok_s[0]
    assert p_gpu > p_cpu * 2.0


def test_onboarding_wizard_persists_profile_and_renders_creator_tag(tmp_path: Path) -> None:
    buf = io.StringIO()
    con = Console(file=buf, force_terminal=False, width=120)
    answers = iter(["Maya", str(tmp_path / "MyProjects"), "3", "Python & Android dev", "4", "http://127.0.0.1:9000", "my-model"])
    prof = run_onboarding_wizard(
        tmp_path / ".baymax",
        console=con,
        input_fn=lambda _prompt: next(answers),
        hw=_fake_hw(16.0),
    )
    assert prof.onboarded is True
    assert prof.user_name == "Maya"
    assert prof.permission_mode == "yolo"
    assert prof.role_notes == "Python & Android dev"
    assert prof.model_tier == "custom-endpoint"
    assert prof.api_base_url == "http://127.0.0.1:9000"
    assert prof.model_id == "my-model"

    loaded = load_user_profile(tmp_path / ".baymax")
    assert loaded.user_name == "Maya" and loaded.onboarded is True

    rendered = buf.getvalue()
    assert BAYMAX_CREATOR_TAG in rendered
    assert "Est. Decode" in rendered and "Est. Prefill" in rendered


def test_dynamic_system_prompt_and_slash_setup_registered() -> None:
    assert "/setup" in SLASH_COMMANDS
    assert any(cmd == "/setup" for cmd, _desc in SLASH_COMMAND_SPECS)

    assert len(BAYMAX_SYSTEM_PROMPT) < 2000
    assert "made by Apoorv Sandilya" in BAYMAX_SYSTEM_PROMPT
    assert "/home/shiv" not in BAYMAX_SYSTEM_PROMPT
    assert "Core 5 210H" not in BAYMAX_SYSTEM_PROMPT

    prof = UserProfile(
        user_name="Maya",
        os_label="Ubuntu 24.04",
        cpu_label="Ryzen 7 7840U",
        ram_total_gib=32.0,
        role_notes="Rust and Android apps",
        onboarded=True,
    )
    sp = build_system_prompt(prof)
    assert len(sp) < 2000
    assert "made by Apoorv Sandilya" in sp
    assert "Maya" in sp
    assert "Ubuntu 24.04" in sp
    assert "Rust and Android apps" in sp


def test_frontlaunch_public_release_hygiene() -> None:
    root = Path(__file__).resolve().parents[1]
    gi = (root / ".gitignore").read_text(encoding="utf-8")
    for blocked in (".baymax/", "models/", "llama-cpp/", "vendor/", "colibri/"):
        assert blocked in gi, f"missing {blocked} in .gitignore"

    for check_dir in (root / "src", root / "skills", root / "scripts"):
        for fp in check_dir.rglob("*"):
            if fp.is_file() and fp.suffix in (".py", ".md", ".toml", ".sh"):
                txt = fp.read_text(encoding="utf-8", errors="replace")
                assert "/home/shiv" not in txt, f"personal path leaked in {fp}"
    assert "/home/shiv" not in (root / "README.md").read_text(encoding="utf-8")
    assert "/home/shiv" not in (root / "pyproject.toml").read_text(encoding="utf-8")
    readme_txt = (root / "README.md").read_text(encoding="utf-8")
    assert "https://github.com/sandilyapoorv/baymax" in readme_txt
    assert "https://huggingface.co/" in readme_txt
    for est in estimate_model_speeds(_fake_hw(16.0)):
        if est.tier != "custom-endpoint":
            assert est.hf_repo.startswith("https://huggingface.co/")
            assert est.hf_url.startswith("https://huggingface.co/")


def test_detect_host_hardware_and_render_table() -> None:
    hw = detect_host_hardware()
    assert hw.cores >= 1 and hw.ram_total_gib >= 0.0
    buf = io.StringIO()
    con = Console(file=buf, force_terminal=False, width=120)
    render_hardware_and_speed_table(hw, estimate_model_speeds(hw), con)
    out = buf.getvalue()
    assert "made by Apoorv Sandilya" in out
    assert "Baymax Micro 4B" in out
