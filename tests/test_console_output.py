# -*- coding: utf-8 -*-
"""cp949 로 나가는 출력에서 print 가 프로그램을 죽이지 않는지 본다.

한국어 윈도에서 'python main.py > log.txt' 처럼 출력을 돌리면 stdout 이 cp949 가 된다.
여기서는 PYTHONIOENCODING=cp949 로 같은 상태를 만든다 — 어느 PC 에서 돌려도 재현된다.

    python -m unittest tests.test_console_output -v
"""
import io
import os
import subprocess
import sys
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from utils.console_output import tolerate_unencodable_output

LINE = '[PSD Quantification \u2014 diff1] 한글 \u03b4\u2013\u03b8'      # psd_diff.py, phase_amplitude_coupling.py 의 글자
SAFE = LINE.replace('\u2014', '\\u2014').replace('\u2013', '\\u2013')

# 진입점을 실제 __main__ 으로 실행한 뒤 같은 프로세스에서 LINE 을 찍는다.
# 진입점은 아래 인자 때문에 아무 일도 하기 전에 SystemExit 로 끝난다.
RUN_ENTRY = """
import runpy, sys
script, line = sys.argv[1], sys.argv[2]
sys.argv = sys.argv[1:2] + sys.argv[3:]
try:
    runpy.run_path(script, run_name='__main__')
except SystemExit:
    pass
else:
    raise RuntimeError('entry point did not exit early')
print(line)
"""


def run_python(*args):
    env = dict(os.environ, PYTHONIOENCODING='cp949')
    return subprocess.run([sys.executable, *args], cwd=ROOT, env=env,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=300)


class ConsoleOutputTests(unittest.TestCase):
    def assert_line_printed(self, proc):
        self.assertEqual(proc.returncode, 0, proc.stderr.decode('cp949', 'replace')[-2000:])
        self.assertIn(SAFE, proc.stdout.decode('cp949'))

    def test_print_fails_without_the_fix(self):
        # 대조군: 이게 실패하지 않으면 아래 테스트들은 아무것도 증명하지 못한다
        proc = run_python('-c', 'import sys; print(sys.argv[1])', LINE)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn(b'UnicodeEncodeError', proc.stderr)

    def test_main(self):
        # temp.csv 는 main.py 가 분석·업로드 전에 거절하는 이름이다
        self.assert_line_printed(run_python('-c', RUN_ENTRY, 'main.py', LINE,
                                            '--DEBUG_MODE', 'True', '--FILE_NAME', 'temp.csv'))

    def test_other_entry_points(self):
        for script, args in (('analysis_server.py', ['--help']),
                             ('remote_submit.py', ['--help'])):
            with self.subTest(script):
                self.assert_line_printed(run_python('-c', RUN_ENTRY, script, LINE, *args))

    def test_build_remote_gui(self):
        # PyInstaller 를 못 찾게 해서 빌드 전에 끝낸다
        block = "import sys; sys.modules['PyInstaller'] = None\n"
        self.assert_line_printed(run_python('-c', block + RUN_ENTRY, 'build_remote_gui.py', LINE))

    def test_encoding_is_kept(self):
        out = io.TextIOWrapper(io.BytesIO(), encoding='cp949')
        with mock.patch.object(sys, 'stdout', out):
            tolerate_unencodable_output()
        self.assertEqual((out.encoding, out.errors), ('cp949', 'backslashreplace'))

    def test_streams_without_reconfigure_are_left_alone(self):
        # pythonw(None) 와 gui.py 의 QueueStream 같은 대체 스트림
        with mock.patch.object(sys, 'stdout', None), mock.patch.object(sys, 'stderr', object()):
            tolerate_unencodable_output()


if __name__ == '__main__':
    unittest.main()
