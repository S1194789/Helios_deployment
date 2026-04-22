# coding: utf-8
import numpy as np
import pylab

from blueviewcore import *

if __name__ == '__main__':
    import sys

    BlueviewCore.loadBlueviewLibrary('./libbvtsdk.so.3.5.0')
    rdr = BlueviewSonFileReader(sys.argv[1]) #,rhoThetaImage = False)
    for ping in rdr:
        pylab.imshow(ping.getMagImage().pixels)
        pylab.show()
