"""Exercise the Tier S decode pack producer with mixed layer ranks and tile layouts."""
import hashlib
from io import BytesIO
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

if sys.flags.safe_path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage_shared as stage
from make_edit import Source, write
from make_edit_ou import MUL1


class TestStageShared(unittest.TestCase):
    def test_mixed_ranks_and_tile_layout(self):
        class Pack(Source):
            def __init__(self):
                pass

            def has(self, name):
                return name.endswith(".mul1")

            def tensor(self, name):
                if name.endswith(".mul1"):
                    return "I32", [1], MUL1
                if name.endswith(".trellis"):
                    return "I16", list(q.shape), q.tobytes()
                return "F16", [dim], (su if name.endswith(".suh") else sv).tobytes()

        dim = 256
        q = np.arange(16 * 16 * 64, dtype="<i2").reshape(16, 16, 64)
        su = np.ones(dim, dtype="<f2")
        sv = -su
        r = np.eye(2, dim, dtype="<f4")
        g = np.full(dim, 0.75, dtype="<f4")
        alpha = np.array([0.25], dtype="<f4")
        base_id = "test/base@abc"
        with tempfile.TemporaryDirectory(prefix=".test-shared-", dir=Path.cwd()) as tmp:
            edit = Path(tmp) / "edit.safetensors"
            output = Path(tmp) / "weights.bin"
            tensors = []
            for layer, proj, directions in ((0, "attn.wo_b", r), (1, "ffn.shared_experts.w2", r[0]),
                                             (2, "ffn.shared_experts.w2", r)):
                tensors.extend((f"layers.{layer}.{proj}.edit.{part}", v)
                               for part, v in (("r", directions), ("g", g), ("alpha", alpha)))
            write(str(edit), tensors, "test", base_id, format_version=2)
            with patch.multiple(stage, LAYERS=3, D=dim, W=dim):
                stage.stage(Pack(), base_id, edit, output)
                with self.assertRaisesRegex(ValueError, "different base pack"):
                    stage.stage(Pack(), "other/base@def", edit, output)
            stream = BytesIO(output.read_bytes())
            edit_id = int(hashlib.sha256(edit.read_bytes()).hexdigest()[:16], 16)
            self.assertEqual(struct.unpack("<8s4IQ", stream.read(32)), (b"TFP5WG02", 3, dim, dim, 0, edit_id))
            # Explicit group-then-K ordering, independent of the stager's NumPy transpose.
            strips = b"".join(q[k, group:group+8].tobytes() for group in (0, 8) for k in range(16))
            for rank in range(3):
                self.assertEqual(struct.unpack("<I", stream.read(4)), (rank,))
                for _ in range(3):
                    self.assertEqual(struct.unpack("<I", stream.read(4)), (8,))
                    self.assertEqual(stream.read(q.nbytes), strips if rank else q.tobytes())
                    self.assertEqual(stream.read(su.nbytes), su.tobytes())
                    self.assertEqual(stream.read(sv.nbytes), sv.tobytes())
                if rank:
                    self.assertEqual(stream.read(4 * rank * dim), r[:rank].tobytes())
                    self.assertEqual(stream.read(4 * dim + 4), g.tobytes() + alpha.tobytes())
            self.assertEqual(stream.read(), b"")


if __name__ == "__main__":
    unittest.main()
