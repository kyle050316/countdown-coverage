"""Guard checks use mocks only; they never contact Vast or stop real processes."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from budget_guard import main, quota_stop_reason


class GuardTests(unittest.TestCase):
    def test_quota_decisions(self):
        lease = {'source':'codex.get_usage_limits','remaining_percent':86,'checked_at':1000.}
        self.assertIsNone(quota_stop_reason(lease,1000.))
        self.assertIsNone(quota_stop_reason(dict(lease,remaining_percent=48),1000.))
        self.assertEqual(quota_stop_reason(dict(lease,remaining_percent=47.99),1000.),'weekly_remaining_below_48')
        self.assertEqual(quota_stop_reason(lease,1181.),'quota_heartbeat_expired')
        self.assertEqual(quota_stop_reason(None,1000.),'quota_unavailable')
        self.assertEqual(quota_stop_reason(dict(lease,remaining_percent=None),1000.),'quota_unavailable')

    def test_platform_stop_survives_cleanup_errors(self):
        class StopAttempted(BaseException):
            pass
        with tempfile.TemporaryDirectory() as temp:
            argv = ['budget_guard.py','--deadline','0','--instance','test-instance',
                    '--quota-lease',str(Path(temp)/'lease.json')]
            with patch.object(sys,'argv',argv), \
                 patch.dict(os.environ,{'CONTAINER_ID':'test-instance','CONTAINER_API_KEY':'test-only-value'}), \
                 patch('budget_guard.halt_experiment',side_effect=subprocess.TimeoutExpired('supervisorctl',30)), \
                 patch('budget_guard.time.sleep'), \
                 patch('budget_guard.Path.write_text',side_effect=PermissionError('mock')), \
                 patch('budget_guard.subprocess.run',side_effect=StopAttempted) as stop:
                with self.assertRaises(StopAttempted):
                    main()
                self.assertEqual(stop.call_args.args[0][:4],['vastai','stop','instance','test-instance'])


if __name__ == '__main__':
    unittest.main()
