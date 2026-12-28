# -*- coding:utf-8 -*-
"""콘솔 출력 때문에 프로그램이 죽지 않게 한다.

한국어 윈도에서 출력을 파일이나 파이프로 돌리면 stdout 인코딩이 cp949 가 된다.
cp949 에 없는 글자(긴 줄표 U+2014 등)를 print 하면 UnicodeEncodeError 가 나고,
분석 도중이면 로그 한 줄 때문에 분석 전체가 실패한다.
"""
import sys


def tolerate_unencodable_output():
    """인코딩할 수 없는 글자를 예외 대신 \\u2014 같은 표기로 찍는다.

    인코딩 자체는 바꾸지 않는다 — 'python main.py > log.txt' 의 결과를 읽는 쪽
    (메모장, PowerShell)은 지금까지와 같은 인코딩을 기대한다.

    진입점(__main__)에서만 부른다. import 만으로 남의 출력 설정을 바꾸지 않기 위해서다.
    """
    for stream in (sys.stdout, sys.stderr):
        # pythonw 에서는 None 이고, gui.py 의 QueueStream 같은 대체 스트림에는 reconfigure 가 없다.
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(errors='backslashreplace')
