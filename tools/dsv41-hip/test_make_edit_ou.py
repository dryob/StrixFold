"""Offline OU conversion tests: synthetic mul1 shard plus the optional real donor."""
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
if sys.flags.safe_path:
    sys.path.insert(0, str(HERE))
from make_edit import PROJ, exl3_weight
from make_edit_ou import DONOR, FORMULA, MUL1, read_donor, read_f32, row_gain


def safetensors(path, tensors, metadata=None):
    header, data = {}, bytearray()
    for name, dtype, shape, raw in tensors:
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [len(data), len(data) + len(raw)]}
        data.extend(raw)
    if metadata is not None:
        header["__metadata__"] = metadata
    raw = json.dumps(header).encode()
    raw += b" " * (-len(raw) % 8)
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + data)


def f32(name, value):
    v = np.asarray(value, dtype="<f4")
    return name, "F32", v.shape, v.tobytes()


class TestMakeEditOU(unittest.TestCase):
    def test_row_gain_and_output_projection(self):
        basis = np.array([[1, 1], [1, -1], [1, 1], [1, -1], [0, 0]], dtype="<f4") / 2
        w = np.array([[1, 2, 3], [-1, 3, 0], [-2, 2, 1], [4, 3, -1], [0, 0, 0]], dtype=np.float64)
        x = np.array([0.3, 2.1, -1.2])
        s = 0.625
        g = row_gain(w, basis, s)
        edited = (np.eye(len(basis)) - s * (basis @ basis.T)) @ w
        scales = np.linalg.norm(w, axis=1) / np.r_[np.linalg.norm(edited, axis=1)[:4], 1]
        scales[-1] = 1
        np.testing.assert_allclose(g, scales, rtol=1e-7)
        y = w @ x
        rank_k = g * (y - s * (basis @ (basis.T @ y)))
        np.testing.assert_allclose(rank_k, (scales[:, None] * edited) @ x, rtol=1e-6)
        np.testing.assert_allclose(np.linalg.norm(g[:, None] * edited, axis=1), np.linalg.norm(w, axis=1), rtol=1e-7)

    def test_annihilated_nonzero_row_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "annihilated"):
            row_gain(np.ones((2, 5)), np.eye(2), 1.0)

    def test_cli_decodes_local_mul1_and_writes_sparse_rank_two(self):
        with tempfile.TemporaryDirectory(prefix=".test-ou-", dir=Path.cwd()) as tmp:
            root = Path(tmp)
            rand = np.random.default_rng(729)
            basis = np.linalg.qr(rand.normal(size=(128, 2)))[0].astype("<f4")
            names = [f"layers.0.{PROJ[0]}", f"layers.39.{PROJ[1]}"]
            strengths = [0.5, 1.25]
            donor = root / "donor.safetensors"
            safetensors(donor, [f32("basis.layer0", basis), f32("basis.layer39", basis),
                                f32(f"strength.layer0.{PROJ[0]}", [strengths[0]]),
                                f32(f"strength.layer39.{PROJ[1]}", strengths[1])], {"formula": FORMULA})
            base = root / "base"
            base.mkdir()
            tensors, expected = [], []
            for name, strength in zip(names, strengths, strict=True):
                q = rand.integers(-32768, 32768, size=(8, 8, 32), dtype="<i2")
                su, sv = rand.choice([-1, 1], size=(2, 128)).astype("<f2")
                tensors.extend([(name + ".mul1", "I32", [], MUL1), (name + ".trellis", "I16", q.shape, q.tobytes()),
                                (name + ".suh", "F16", su.shape, su.tobytes()), (name + ".svh", "F16", sv.shape, sv.tobytes())])
                w = exl3_weight(q, su, sv)
                v = (np.eye(128) - strength * (basis.astype(np.float64) @ basis.T)) @ w
                expected.append(np.linalg.norm(w, axis=1) / np.linalg.norm(v, axis=1))
            safetensors(base / "model.safetensors", tensors)
            (base / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {
                name: "model.safetensors" for name, *_ in tensors}}))
            out = root / "out.safetensors"
            base_id = "test/base@0123456789"
            run = subprocess.run([sys.executable, "-I", "-B", str(HERE / "make_edit_ou.py"), str(out),
                                  "--donor", str(donor), "--base", str(base), "--base-id", base_id],
                                 check=True, capture_output=True, text=True)
            self.assertIn(hashlib.sha256(out.read_bytes()).hexdigest(), run.stdout)
            metadata, edits = read_f32(out)
            self.assertEqual(metadata, {"format": "strixfold-edit/2", "base": base_id, "finetune": DONOR})
            self.assertEqual(set(edits), {f"{name}.edit.{part}" for name in names for part in ("r", "g", "alpha")})
            for name, strength, gain in zip(names, strengths, expected, strict=True):
                np.testing.assert_array_equal(edits[name + ".edit.r"], basis.T)
                np.testing.assert_array_equal(edits[name + ".edit.alpha"], [strength])
                np.testing.assert_allclose(edits[name + ".edit.g"], gain, rtol=1e-7)

    def test_real_donor_projection_sets(self):
        evidence = HERE.parents[2] / "evidence" / "ou-edit.safetensors"
        path = Path(os.environ.get("OU_EDIT_SAFETENSORS", evidence))
        if not path.is_file() and "OU_EDIT_SAFETENSORS" not in os.environ:
            self.skipTest("real donor unavailable; set OU_EDIT_SAFETENSORS")
        edits = read_donor(path)
        self.assertEqual(set(edits), {(i, PROJ[0]) for i in range(32)} | {(i, PROJ[1]) for i in range(10, 40)})
        self.assertTrue(all(basis.shape == (5120, 2) for basis, _ in edits.values()))
        self.assertIs(edits[10, PROJ[0]][0], edits[10, PROJ[1]][0])


if __name__ == "__main__":
    unittest.main()
