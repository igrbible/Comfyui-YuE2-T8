"""Standalone accompaniment export reuses the conversion cache without a voice model."""
import json
from pathlib import Path
import queue
import tempfile
import threading
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

from app.yue2_app import service, voice_worker


class StemExportTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = root = Path(temp.name).resolve()
        self.outputs = root / "outputs/jobs"
        self.original = self.outputs / "20261201-120000-12345678/artifacts/song.wav"
        self.original.parent.mkdir(parents=True)
        sf.write(self.original, np.zeros((480, 2)), 48000)
        (root / "models").mkdir()
        (root / "models/VOICE_MODEL_MANIFEST.json").write_text('{"components":{"Demucs":{}}}')
        self.store = store = object.__new__(service.JobStore)
        store.lock = threading.RLock()
        store.storage_lock = threading.RLock()
        store.updating = False
        store.jobs = {}
        store.current_id = store.current_process = None
        store.pending = queue.Queue()
        self.capabilities = {"stem_export": True}
        self.enterContext(patch.object(service, "ROOT", root))
        self.enterContext(patch.object(service, "OUTPUTS", self.outputs))
        self.enterContext(patch.object(service, "runtime_ready", return_value={"capabilities": self.capabilities}))
        self.enterContext(patch.object(voice_worker, "configure_environment"))
        self.enterContext(patch("torch.cuda.is_available", return_value=False))

    def test_job_file_to_two_tracks_without_conversion(self):
        before = self.original.read_bytes()
        ref = {"$job_file": {"job_id": self.original.parents[1].name, "relative": "artifacts/song.wav"}}
        def separate(root, source, ctx, vocal, backing, *, device):
            self.assertEqual(device, "cpu")
            self.assertEqual(source.read_bytes(), before)
            sf.write(vocal, np.full((441, 2), .2), 44100)
            sf.write(backing, np.full((441, 2), .1), 44100)
        with patch.object(self.store, "get", return_value={"status": "complete"}), \
                patch.object(voice_worker, "_separate_vocals", side_effect=separate) as split, \
                patch.object(voice_worker, "_run_seed_vc") as convert:
            for i in range(2):
                task = self.store.create("separate_stems", {"source_path": ref, "project_id": str(i)},
                                         source="webui", result_panel="plan")
                job_dir = Path(task["job_dir"])
                self.assertEqual(task["result_panel"], "plan")
                self.assertEqual(voice_worker.main(["--root", str(self.root), "--job-dir", str(job_dir)]), 0)
                status = json.loads((job_dir / "status.json").read_text(encoding="utf8"))
                self.assertEqual(status["status"], "complete")
                self.assertEqual(status["separation_cache_hit"], bool(i))
                result = status["result"]
                self.assertEqual(result["audio"], result["accompaniment"])
                self.assertNotEqual(result["audio"], result["separated_vocal"])
                for key in ("audio", "separated_vocal"):
                    self.assertEqual(sf.info(result[key]).frames, 441)
                self.assertTrue(Path(result["manifest"]).is_file())
            split.assert_called_once()
            convert.assert_not_called()
        self.assertEqual(self.original.read_bytes(), before)

    def test_reject_missing_resources_and_outside_sources(self):
        self.capabilities.clear()
        with self.assertRaisesRegex(ValueError, "Demucs"):
            self.store.create("separate_stems", {"source_path": str(self.original)})
        self.capabilities["stem_export"] = True
        with self.assertRaises(ValueError):
            self.store.create("separate_stems", {"source_path": str(self.root / "models/VOICE_MODEL_MANIFEST.json")})
        self.assertTrue(self.store.pending.empty())
