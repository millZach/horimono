# Usage: python tools/check_eye_adapt.py <horimono> <tatara-cook> <compare_frames> <tests/assets> <out-dir>
"""Verify eye adaptation (ADR 0022): off-path picture & pass parity, dark golden, known-answer stops, cut+scale at two frame rates, and repeatability."""
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parent.parent


def run(cmd, **kwargs):
    print("+", *map(str, cmd), flush=True)
    res = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, **kwargs)
    if res.returncode != 0:
        sys.stderr.write(res.stdout)
        sys.stderr.write(res.stderr)
        sys.exit(f"Command failed ({res.returncode}): {cmd[0]}")
    return res


def edit_glb(path: Path, edit):
    raw = path.read_bytes()
    end = 20 + struct.unpack_from("<I", raw, 12)[0]
    doc, blob = json.loads(raw[20:end]), bytearray(raw[end + 8:])
    edit(doc)
    text = json.dumps(doc, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    path.write_bytes(
        struct.pack("<4sIII4s", b"glTF", 2, 28 + len(text) + len(blob), len(text), b"JSON")
        + text
        + struct.pack("<I4s", len(blob), b"BIN\0")
        + blob
    )


def main():
    if len(sys.argv) != 6:
        sys.exit("Usage: python tools/check_eye_adapt.py <horimono> <tatara-cook> <compare_frames> <tests/assets> <out-dir>")
    exe, cooker, compare, assets, out = (Path(a).resolve() for a in sys.argv[1:6])
    out.mkdir(parents=True, exist_ok=True)

    # 1. Off-path picture and pass-list parity: off path must match the baseline picture,
    #    add no pass, and emit no eye_adapt fields.
    off_png, off_json = out / "fixture-off.png", out / "fixture-off.json"
    on_png, on_json = out / "fixture-on.png", out / "fixture-on.json"
    run([exe, "--scene", "fixture", "--camera", "wide", "--time", "12", "--validate",
         "--size", "960x540", "--frames", "60", "--capture", off_png, "--timings", off_json], timeout=180)
    run([compare, ROOT / "tests/golden/fixture-wide.png", off_png], timeout=60)
    run([exe, "--scene", "fixture", "--camera", "wide", "--time", "12", "--eye-adapt", "--validate",
         "--size", "960x540", "--frames", "8", "--capture", on_png, "--timings", on_json], timeout=180)
    off_data = json.loads(off_json.read_text())
    on_data = json.loads(on_json.read_text())
    assert "eye_adapt" not in off_data, "Off path unexpectedly emitted eye_adapt metadata"
    off_passes = set(off_data["frames"][-1]["gpu_pass_ms"].keys())
    on_passes = set(on_data["frames"][-1]["gpu_pass_ms"].keys())
    assert "Eye histogram" not in off_passes and "Eye adapt" not in off_passes, f"Off path ran eye passes: {off_passes}"
    assert "eye_mean_log2" not in off_data["frames"][-1], "Off path unexpectedly emitted eye_mean_log2"
    assert on_passes - off_passes == {"Eye histogram", "Eye adapt"}, f"Unexpected pass delta: {on_passes ^ off_passes}"
    assert off_passes - on_passes == set(), f"Passes missing when eye-adapt enabled: {off_passes - on_passes}"
    print("PASS off-path picture & pass-list parity:", sorted(off_passes), flush=True)

    # 2. Dark fixture golden with --eye-adapt on (clearly nonzero exposure offset).
    dark_png, dark_json = out / "fixture-night-eye-adapt.png", out / "fixture-night-eye-adapt.json"
    res = run([exe, "--scene", "fixture", "--camera", "wide", "--time", "22", "--eye-adapt", "--validate",
               "--size", "960x540", "--frames", "60", "--capture", dark_png, "--timings", dark_json], timeout=180)
    assert "Eye adapt: mean_log2=" in res.stdout and "adapted_stops=" in res.stdout, \
        f"Missing eye-adapt log line in stdout:\n{res.stdout}"
    dark_last = json.loads(dark_json.read_text())["frames"][-1]
    dark_offset = dark_last["eye_adapted_stops"] - 0.9
    assert dark_offset > 1.0, f"Expected clearly nonzero dark lift (> 1.0 stops), got {dark_offset:+.3f}"
    golden = ROOT / "tests/golden/fixture-night-eye-adapt.png"
    run([compare, golden, dark_png], timeout=60)
    print(f"PASS dark fixture golden: mean_log2={dark_last['eye_mean_log2']:.3f}, "
          f"adapted_stops={dark_last['eye_adapted_stops']:.3f} (offset {dark_offset:+.3f} stops)", flush=True)

    # 3. Known-answer adapted stops on a uniform emissive card (Y = 0.5 -> log2(Y) = -1.0).
    with tempfile.TemporaryDirectory(dir=out) as tmp_str:
        tmp = Path(tmp_str)
        src = tmp / "src"
        art = tmp / "art"
        cooked = art / "cooked"
        shutil.copytree(assets, src, ignore=shutil.ignore_patterns("characters", "anim", "world"))

        def make_uniform_emissive(doc):
            mat = doc["materials"][0]
            mat.pop("alphaMode", None)
            pbr = mat["pbrMetallicRoughness"]
            pbr["baseColorFactor"] = [0.0, 0.0, 0.0, 1.0]
            pbr["roughnessFactor"] = 1.0
            pbr["metallicFactor"] = 0.0
            mat["emissiveFactor"] = [0.5, 0.5, 0.5]
            mat.pop("emissiveTexture", None)

        edit_glb(src / "card.glb", make_uniform_emissive)
        scene_path = src / "fixture.scene.json"
        base_scene = json.loads(scene_path.read_text())
        base_scene["placements"] = [
            {"asset": "card", "position": [0.0, -19.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [20.0, 20.0, 1.0]}
        ]
        base_scene["cameras"] = [
            {"name": "wide", "position": [0.0, 1.0, 2.0], "rotation": [0.0, 0.0, 0.0, 1.0], "vertical_fov_degrees": 45.0}
        ]
        base_scene["exposure_stops"] = 0.0

        # Case 3a: Fallback anchor (log2(0.18) - 0.0 = -2.47393) -> expected 0.0 + 0.65 * (-2.47393 - (-1.0)) = -0.95806.
        scene_path.write_text(json.dumps(base_scene))
        run([cooker, src, cooked], timeout=120)
        ka_json = out / "known-answer-fallback.json"
        run([exe, "--art", art, "--scene", "fixture", "--camera", "wide", "--time", "22", "--eye-adapt", "--validate",
             "--size", "640x360", "--frames", "8", "--capture", out / "known-answer-fallback.png",
             "--timings", ka_json], timeout=180)
        last_a = json.loads(ka_json.read_text())["frames"][-1]
        expected_mean = -1.0
        expected_stops = 0.0 + 0.65 * (math.log2(0.18) - expected_mean)
        assert abs(last_a["eye_mean_log2"] - expected_mean) < 0.04, \
            f"Known-answer mean_log2 mismatch: got {last_a['eye_mean_log2']:.4f}, expected {expected_mean:.4f}"
        assert abs(last_a["eye_adapted_stops"] - expected_stops) < 0.03, \
            f"Known-answer adapted_stops mismatch: got {last_a['eye_adapted_stops']:.4f}, expected {expected_stops:.4f}"
        print(f"PASS known-answer fallback: mean={last_a['eye_mean_log2']:.4f} (exp {expected_mean:.4f}), "
              f"stops={last_a['eye_adapted_stops']:.4f} (exp {expected_stops:.4f})", flush=True)

        # Case 3b: Scene-driven eye_adaptation=true + eye_anchor_log2=-1.0 (no --eye-adapt CLI flag) -> 0.000 stops.
        anchored = dict(base_scene, eye_adaptation=True, eye_anchor_log2=-1.0)
        scene_path.write_text(json.dumps(anchored))
        run([cooker, src, cooked], timeout=120)
        kb_json = out / "known-answer-anchored.json"
        run([exe, "--art", art, "--scene", "fixture", "--camera", "wide", "--time", "22", "--validate",
             "--size", "640x360", "--frames", "8", "--capture", out / "known-answer-anchored.png",
             "--timings", kb_json], timeout=180)
        last_b = json.loads(kb_json.read_text())["frames"][-1]
        assert abs(last_b["eye_adapted_stops"] - 0.0) < 0.03, \
            f"Anchored scene adapted_stops mismatch: got {last_b['eye_adapted_stops']:.4f}, expected 0.0000"
        print(f"PASS scene-driven anchored: stops={last_b['eye_adapted_stops']:.4f} (exp 0.0000)", flush=True)

        # Case 3c: exposure_range_stops=[0, 0] pins exposure at base even with --eye-adapt on.
        pinned = dict(base_scene, exposure_range_stops=[0.0, 0.0])
        scene_path.write_text(json.dumps(pinned))
        run([cooker, src, cooked], timeout=120)
        kc_json = out / "known-answer-pinned.json"
        run([exe, "--art", art, "--scene", "fixture", "--camera", "wide", "--time", "22", "--eye-adapt", "--validate",
             "--size", "640x360", "--frames", "8", "--capture", out / "known-answer-pinned.png",
             "--timings", kc_json], timeout=180)
        last_c = json.loads(kc_json.read_text())["frames"][-1]
        assert abs(last_c["eye_adapted_stops"] - 0.0) < 1e-4, \
            f"Pinned scene adapted_stops mismatch: got {last_c['eye_adapted_stops']:.6f}, expected 0.0000"
        print(f"PASS scene-pinned range [0,0]: stops={last_c['eye_adapted_stops']:.4f}", flush=True)

        # Case 3d: explicit eye_adaptation=false with unused anchor/range renders byte-identical to a plain scene.
        plain_off = out / "plain-off.png"
        explicit_off = out / "explicit-off.png"
        scene_path.write_text(json.dumps(base_scene))
        run([cooker, src, cooked], timeout=120)
        run([exe, "--art", art, "--scene", "fixture", "--camera", "wide", "--time", "12", "--validate",
             "--size", "640x360", "--frames", "8", "--capture", plain_off], timeout=180)
        explicit_scene = dict(base_scene, eye_adaptation=False, eye_anchor_log2=-5.0,
                              exposure_range_stops=[-2.0, 4.0])
        scene_path.write_text(json.dumps(explicit_scene))
        run([cooker, src, cooked], timeout=120)
        run([exe, "--art", art, "--scene", "fixture", "--camera", "wide", "--time", "12", "--validate",
             "--size", "640x360", "--frames", "8", "--capture", explicit_off], timeout=180)
        assert hashlib.sha256(plain_off.read_bytes()).hexdigest() == hashlib.sha256(explicit_off.read_bytes()).hexdigest(), \
            "Scene with eye_adaptation=false differed from plain scene"
        print("PASS explicit eye_adaptation=false byte-identical to plain scene", flush=True)

        # Case 3e: non-lit debug view holds initial base exposure (0.0) even when
        # exposure_range_stops=[1.0, 2.0] excludes 0.0 (fails if eyeAdaptCS hold is removed).
        ex_range = dict(base_scene, exposure_range_stops=[1.0, 2.0])
        scene_path.write_text(json.dumps(ex_range))
        run([cooker, src, cooked], timeout=120)
        for view_name in ("indirect", "base"):
            kh_json = out / f"hold-excluded-range-{view_name}.json"
            run([exe, "--art", art, "--scene", "fixture", "--camera", "wide", "--time", "22",
                 "--view", view_name, "--eye-adapt", "--validate", "--size", "640x360", "--frames", "8",
                 "--capture", out / f"hold-excluded-range-{view_name}.png", "--timings", kh_json], timeout=180)
            kh_frames = json.loads(kh_json.read_text())["frames"]
            for idx, f in enumerate(kh_frames):
                assert abs(f["eye_adapted_stops"] - 0.0) < 1e-4, \
                    f"Excluded-range debug view {view_name!r} failed to hold base 0.0 at f{idx}: got {f['eye_adapted_stops']:.5f}"
        print("PASS excluded-range [1,2] debug views hold base exposure 0.00000 across 8 frames", flush=True)

    # 4. Combined camera cut (F2) + Auto render-scale step at two frame rates (60 Hz and 300 Hz).
    # Start near dusk (17.8 h) where target exposure sits inside the unclamped adaptation range,
    # ramp sun smoothly with ']' (causing nonzero smooth exposure drift across the scale step),
    # then cut with F2 to verify immediate snap and zero invalid pixels at both 60 Hz and 300 Hz.
    cut_script = out / "cut-and-scale.json"
    cut_script.write_text(json.dumps([
        {"frame": 0, "hold": ["]"]},
        {"frame": 18, "hold": ["F2"]},
        {"frame": 19, "hold": ["W", "Shift", "]"], "look": [3.0, -1.0]},
        {"frame": 26, "hold": ["F2"]},
        {"frame": 27, "hold": []},
    ], indent=2))
    steps_by_hz = {}
    for hz in (60, 300):
        png_path = out / f"cut-scale-{hz}hz.png"
        json_path = out / f"cut-scale-{hz}hz.json"
        res = run([exe, "--scene", "playground", "--camera", "follow", "--time", "17.8",
                   "--eye-adapt", "--validate", "--render-scale", "auto", "--frame-budget", "0.5",
                   "--step-hz", str(hz), "--script", cut_script, "--frames", "36",
                   "--size", "1280x720", "--capture", png_path, "--timings", json_path], timeout=180)
        nf = re.search(r"Non-finite pixels:\s*HDR\s+(\d+),\s*Indirect\s+(\d+)", res.stdout)
        assert nf and int(nf.group(1)) == 0 and int(nf.group(2)) == 0, f"Invalid pixels at {hz} Hz:\n{res.stdout}"
        frames = json.loads(json_path.read_text())["frames"]
        sizes = {(f["render_width"], f["render_height"]) for f in frames}
        assert len(sizes) >= 2, f"Expected a render-scale step at {hz} Hz, got sizes={sizes}"
        dt = 1.0 / float(hz)
        max_non_cut_err = 0.0
        max_non_cut_step = 0.0
        for idx, f in enumerate(frames):
            mean_l = f["eye_mean_log2"]
            tgt = f["eye_target_stops"]
            adp = f["eye_adapted_stops"]
            assert math.isfinite(mean_l) and math.isfinite(tgt) and math.isfinite(adp), f"Non-finite eye state at f{idx}"
            if idx in (0, 18, 26):
                assert abs(adp - tgt) < 1e-3, f"Expected cut snap at {hz} Hz f{idx}: adp={adp} tgt={tgt}"
            else:
                prev_adp = frames[idx - 1]["eye_adapted_stops"]
                tau = 0.25 if tgt < prev_adp else 1.20
                expected = tgt + (prev_adp - tgt) * math.exp(-dt / tau)
                err = abs(adp - expected)
                max_non_cut_err = max(max_non_cut_err, err)
                max_non_cut_step = max(max_non_cut_step, abs(adp - prev_adp))
                assert err < 0.005, f"Unexpected exposure law error at {hz} Hz f{idx}: got {adp:.5f} exp {expected:.5f}"
        assert max_non_cut_step > 0.001, f"Exposure stayed flat at {hz} Hz; check did not exercise smoothing"
        steps_by_hz[hz] = max_non_cut_step
        print(f"PASS cut+scale {hz} Hz: sizes={sorted(sizes)}, max_law_err={max_non_cut_err:.6f}, "
              f"max_non_cut_step={max_non_cut_step:.5f} stops, HDR/Ind invalid=0", flush=True)
    assert steps_by_hz[300] < steps_by_hz[60] * 0.5, \
        f"Expected 300 Hz per-frame step ({steps_by_hz[300]:.5f}) to be much smaller than 60 Hz ({steps_by_hz[60]:.5f})"

    # 5. Byte-for-byte repeatability across two scripted --eye-adapt runs.
    rep1, rep2 = out / "repeat-1.png", out / "repeat-2.png"
    for target in (rep1, rep2):
        run([exe, "--scene", "playground", "--camera", "stride", "--script", ROOT / "tests/scripts/walk.json",
             "--frames", "20", "--size", "960x540", "--eye-adapt", "--capture", target], timeout=180)
    h1 = hashlib.sha256(rep1.read_bytes()).hexdigest()
    h2 = hashlib.sha256(rep2.read_bytes()).hexdigest()
    assert h1 == h2, f"Repeatability failed: {h1} != {h2}"
    print(f"PASS repeatability (sha256={h1[:16]}...)", flush=True)

    # 6. Non-lit debug views hold exposure without metering the debug picture,
    #    continue smoothly on return without a cut, and snap on return if a cut
    #    (or frame 0) arrived while held.
    for view_name, hour in (("indirect", "12"), ("base", "22")):
        dbg_png = out / f"debug-hold-{view_name}.png"
        dbg_json = out / f"debug-hold-{view_name}.json"
        run([exe, "--scene", "fixture", "--camera", "wide", "--time", hour, "--view", view_name,
             "--eye-adapt", "--validate", "--size", "640x360", "--frames", "8",
             "--capture", dbg_png, "--timings", dbg_json], timeout=180)
        dbg_frames = json.loads(dbg_json.read_text())["frames"]
        for idx, f in enumerate(dbg_frames):
            assert abs(f["eye_adapted_stops"] - 0.9) < 1e-4, \
                f"Debug view {view_name!r} drifted exposure at f{idx}: got {f['eye_adapted_stops']:.5f}, expected held 0.90000"
        print(f"PASS debug view {view_name!r} holds exposure at 0.90000 across {len(dbg_frames)} frames", flush=True)

    # 6b. Lit -> debug -> lit with no cut: use the dusk ramp (without F2) so the
    #     return target sits >0.4 stops from the held value, proving the hold stays
    #     fixed during debug and return continues smoothly (neither snaps nor resets to base).
    nocut_script = out / "hold-nocut-dusk.json"
    nocut_script.write_text(json.dumps([
        {"frame": 9, "hold": ["]"]},
        {"frame": 46, "hold": []},
    ], indent=2))
    rt_json = out / "lit-debug-lit-nocut.json"
    run([exe, "--scene", "playground", "--camera", "follow", "--time", "17.0", "--eye-adapt", "--validate",
         "--size", "640x360", "--frames", "50", "--script", nocut_script,
         "--switch-view", "6:indirect", "--switch-view", "46:lit",
         "--capture", out / "lit-debug-lit-nocut.png", "--timings", rt_json], timeout=180)
    rt_frames = json.loads(rt_json.read_text())["frames"]
    held = rt_frames[5]["eye_adapted_stops"]
    assert abs(held - 0.9) > 0.05, f"Expected pre-hold lit exposure distinct from base 0.9, got {held:.5f}"
    for idx in range(6, 46):
        got = rt_frames[idx]["eye_adapted_stops"]
        assert abs(got - held) < 1e-4, f"Lit->debug hold drifted at f{idx}: got {got:.5f}, expected {held:.5f}"
    f46 = rt_frames[46]
    assert abs(f46["eye_target_stops"] - held) > 0.4, \
        f"No-cut return needs target well separated from held (>0.4 stops): held={held:.4f}, tgt={f46['eye_target_stops']:.4f}"
    prev = held
    for idx in range(46, len(rt_frames)):
        got, tgt = rt_frames[idx]["eye_adapted_stops"], rt_frames[idx]["eye_target_stops"]
        exp = tgt + (prev - tgt) * math.exp(-(1.0 / 60.0) / (0.25 if tgt < prev else 1.20))
        assert abs(got - exp) < 0.005, \
            f"Return from debug without cut did not continue from held {held:.5f} at f{idx}: got {got:.5f}, exp {exp:.5f} (tgt {tgt:.5f})"
        prev = got
    print(f"PASS lit->debug->lit (no cut): held {held:.4f} across f6..f45, resumed smoothly across f46..f{len(rt_frames) - 1} (f46={f46['eye_adapted_stops']:.4f}, tgt {f46['eye_target_stops']:.4f})", flush=True)

    # 6c. Start in debug view at night, then switch to lit: the pending frame-0 snap
    #     must fire on the first lit frame instead of drifting slowly from base 0.9.
    sd_json = out / "start-debug-then-lit.json"
    run([exe, "--scene", "fixture", "--camera", "wide", "--time", "22", "--view", "indirect",
         "--eye-adapt", "--validate", "--size", "640x360", "--frames", "10", "--switch-view", "6:lit",
         "--capture", out / "start-debug-then-lit.png", "--timings", sd_json], timeout=180)
    sd_frames = json.loads(sd_json.read_text())["frames"]
    for idx in range(6):
        assert abs(sd_frames[idx]["eye_adapted_stops"] - 0.9) < 1e-4, \
            f"Start-in-debug drifted at f{idx}: got {sd_frames[idx]['eye_adapted_stops']:.5f}"
    sd6 = sd_frames[6]
    assert sd6["eye_target_stops"] > 2.0, f"Expected dark night target > 2.0, got {sd6['eye_target_stops']:.4f}"
    assert abs(sd6["eye_adapted_stops"] - sd6["eye_target_stops"]) < 1e-3, \
        f"Start-in-debug lost frame-0 snap on first lit frame f6: adapted={sd6['eye_adapted_stops']:.5f}, target={sd6['eye_target_stops']:.5f}"
    print(f"PASS start-in-debug->lit: held 0.9000 across f0..f5, snapped at f6={sd6['eye_adapted_stops']:.4f} (tgt {sd6['eye_target_stops']:.4f})", flush=True)

    # 6d. Lit -> debug (F2 fly cut at f8 while held, smooth sun darkening f9..f45
    #     below the 0.125 h/frame timeJump threshold so ONLY the f8 F2 cut can trigger
    #     a snap) -> lit at f46: must snap immediately to the dark target on f46.
    hold_cut_script = out / "hold-cut-f2.json"
    hold_cut_script.write_text(json.dumps([
        {"frame": 8, "hold": ["F2"]},
        {"frame": 9, "hold": ["]"]},
        {"frame": 46, "hold": []},
    ], indent=2))
    hc_json = out / "lit-debug-cut-lit.json"
    run([exe, "--scene", "playground", "--camera", "follow", "--time", "17.0", "--eye-adapt", "--validate",
         "--size", "640x360", "--frames", "50", "--script", hold_cut_script,
         "--switch-view", "6:indirect", "--switch-view", "46:lit",
         "--capture", out / "lit-debug-cut-lit.png", "--timings", hc_json], timeout=180)
    hc_frames = json.loads(hc_json.read_text())["frames"]
    hc_held = hc_frames[5]["eye_adapted_stops"]
    for idx in range(6, 46):
        assert abs(hc_frames[idx]["eye_adapted_stops"] - hc_held) < 1e-4, \
            f"Cut-during-hold drifted while held at f{idx}: got {hc_frames[idx]['eye_adapted_stops']:.5f}, held {hc_held:.5f}"
    hc46 = hc_frames[46]
    assert abs(hc46["eye_target_stops"] - hc_held) > 0.4, \
        f"Cut-during-hold test needs a large luminance shift (>0.4 stops): held={hc_held:.4f}, tgt={hc46['eye_target_stops']:.4f}"
    assert abs(hc46["eye_adapted_stops"] - hc46["eye_target_stops"]) < 1e-3, \
        f"Cut during debug hold did not snap at first lit frame f46: adapted={hc46['eye_adapted_stops']:.5f}, target={hc46['eye_target_stops']:.5f}, held={hc_held:.5f}"
    print(f"PASS lit->debug(F2 cut)->lit: held {hc_held:.4f} across f6..f45, snapped at f46={hc46['eye_adapted_stops']:.4f} (tgt {hc46['eye_target_stops']:.4f})", flush=True)


if __name__ == "__main__":
    main()
