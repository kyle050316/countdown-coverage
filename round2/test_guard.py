import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import guard


class GuardTests(unittest.TestCase):
    def test_cleanup_timeout_still_requests_platform_stop(self):
        calls=[]
        class PlatformStopReached(BaseException):pass
        def run(command,**kwargs):
            calls.append(command)
            if command[0]=='supervisorctl':raise subprocess.TimeoutExpired(command,15)
            if command[:3]==['vastai','stop','instance']:raise PlatformStopReached()
            raise AssertionError(command)
        with tempfile.TemporaryDirectory() as tmp:
            argv=['guard.py','--deadline','0','--root',tmp,'--instance','test-instance']
            with patch.object(sys,'argv',argv),patch.dict(os.environ,{'CONTAINER_ID':'test-instance','CONTAINER_API_KEY':'test-key'}),patch.object(guard.subprocess,'run',run):
                with self.assertRaises(PlatformStopReached):guard.main()
            self.assertTrue((Path(tmp)/'STOP_REQUESTED').exists())
        self.assertEqual(calls[-1][:4],['vastai','stop','instance','test-instance'])


if __name__=='__main__':unittest.main()
