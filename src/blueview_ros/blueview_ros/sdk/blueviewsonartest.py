# coding: utf-8
import numpy as np
import pylab

from blueviewcore import *

if __name__ == '__main__':
    import sys

    BlueviewCore.loadBlueviewLibrary('./libbvtsdk.so.3.5.0')
    # 0: 2250
    # 1: 900
    sonar = BlueviewSonar(sys.argv[1],0,rhoThetaImage = True)
    sonar.startRecord('test.son')
    while True:
        ping = sonar.ping()
        sonar.record(ping)
        pylab.imshow(ping.getMagImage().pixels)
        pylab.show()

    sonar.stopRecord()
