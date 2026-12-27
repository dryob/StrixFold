"""Staged payloads must survive cutting without another strip transpose."""
import tempfile
import unittest
from pathlib import Path

from cut_p14 import cut
from stage_p14 import Payload, Span, write_pack


class CutPackTest(unittest.TestCase):
    def test_suffix_and_intermediate(self):
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryFile() as f:
            root = Path(tmp)
            f.write(bytes(range(256)) * 32)
            names = ['cos', 'sin', '15.am.fn', '16.qa.tr', '17.ranks.1.experts.w2.tr.3',
                     '18.ranks.0.oe.r', '19.fm.fn', '20.idx.tr']
            parts = [Payload(name, (Span(f, 543 * i, 543),), (10 if '.tr' in name else 0))
                     for i, name in enumerate(names)]
            for edit in (None, 0x12345678):
                write_pack(root / 'input', 8192, parts, edit)
                for stop, retained in [(21, parts[3:]), (18, parts[3:5])]:
                    cut(root / 'input', 16, root / 'cut', stop)
                    write_pack(root / 'expected', 8192, parts[:2] + retained, edit)
                    self.assertEqual((root / 'cut').read_bytes(), (root / 'expected').read_bytes())
