import argparse
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, call

from scripts.cwru import download_raw


class DownloadRawCliTests(unittest.TestCase):
    def test_parses_multiple_experiments_and_rpms(self):
        args = download_raw.parse_args(
            [
                "--experiments",
                "12DriveEndFault",
                "12FanEndFault",
                "--rpms",
                "1797",
                "1772",
                "--data-dir",
                "/tmp/cwru",
                "--length",
                "1024",
            ]
        )

        self.assertEqual(args.experiments, ["12DriveEndFault", "12FanEndFault"])
        self.assertEqual(args.rpms, ["1797", "1772"])
        self.assertEqual(args.data_dir, Path("/tmp/cwru"))
        self.assertEqual(args.length, 1024)

    def test_downloads_every_experiment_rpm_pair(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            cwru = Mock()
            exit_code = download_raw.download_datasets(
                ["12DriveEndFault", "48DriveEndFault"],
                ["1797", "1772"],
                data_dir,
                384,
                cwru_factory=cwru,
            )

        self.assertEqual(exit_code, 0)
        self.assertEqual(
            cwru.call_args_list,
            [
                call("12DriveEndFault", "1797", 384, str(data_dir)),
                call("12DriveEndFault", "1772", 384, str(data_dir)),
                call("48DriveEndFault", "1797", 384, str(data_dir)),
                call("48DriveEndFault", "1772", 384, str(data_dir)),
            ],
        )

    def test_reports_failure_with_nonzero_exit_code(self):
        cwru = Mock(side_effect=RuntimeError("network failure"))
        exit_code = download_raw.download_datasets(
            ["12DriveEndFault"],
            ["1797"],
            Path("/tmp/cwru"),
            384,
            cwru_factory=cwru,
        )

        self.assertEqual(exit_code, 1)

    def test_rejects_nonpositive_length(self):
        with self.assertRaises(SystemExit) as raised:
            download_raw.parse_args(["--length", "0"])

        self.assertEqual(raised.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
