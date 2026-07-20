# coding: utf-8
import os
import os.path
import time
from numpy.ctypeslib import ndpointer
from ctypes import *
import numpy as np
import pylab

class BlueviewException(Exception):
    def __init__(self,bvt,ret):
        self.ret = ret
        self.msg = c_char_p(bvt.BVTError_GetString(ret)).value

    def __str__(self):
        return '%d: %s' % (self.ret,self.msg)

class BlueviewCore(object):
    BVTHEAD_IMAGE_XY = 0
    BVTHEAD_IMAGE_RTHETA = 1
    BVTHEAD_IMAGE_PROCESSING_METHOD_A = 0
    BVTHEAD_IMAGE_PROCESSING_METHOD_B = 1

    bvt = None

    @classmethod
    def loadBlueviewLibrary(cls,libPath):
        if cls.bvt == None:
            # chargement de la librairie partagee du sdk blueview
            cls.bvt = cdll.LoadLibrary(libPath)

            # prototypage des fonctions utilisees

            # fonctions utilisant la structure sonar
            cls.bvt.BVTSonar_Create.restype = c_void_p
            cls.bvt.BVTSonar_Open.restype = c_int
            cls.bvt.BVTSonar_Open.argtypes = [c_void_p,c_char_p,c_char_p]
            cls.bvt.BVTSonar_Destroy.argtypes = [c_void_p]
            cls.bvt.BVTSonar_CreateFile.restype = c_int
            cls.bvt.BVTSonar_CreateFile.argtypes = [c_void_p,c_char_p,c_void_p,c_char_p]
            cls.bvt.BVTSonar_GetHead.restype = c_int
            cls.bvt.BVTSonar_GetHead.argtypes = [c_void_p,c_int,c_void_p]
            cls.bvt.BVTSonar_GetSonarName.restype = c_int
            cls.bvt.BVTSonar_GetSonarName.argtypes = [c_void_p,c_char_p,c_int]
            cls.bvt.BVTSonar_GetSonarTypeAsString.restype = c_int
            cls.bvt.BVTSonar_GetSonarTypeAsString.argtypes = [c_void_p,c_char_p,c_int]
            cls.bvt.BVTSonar_GetHeadCount.restype = c_int
            cls.bvt.BVTSonar_GetHeadCount.argtypes = [c_void_p]
            cls.bvt.BVTSonar_GetSerialNumber.restype = c_int
            cls.bvt.BVTSonar_GetSerialNumber.argtypes = [c_void_p,c_char_p,c_int]

            # fonctions gerant les numeros et messages d'erreur
            cls.bvt.BVTError_GetName.restype = c_char_p
            cls.bvt.BVTError_GetName.argtypes = [c_int]
            cls.bvt.BVTError_GetString.restype = c_char_p
            cls.bvt.BVTError_GetString.argtypes = [c_int]

            # fonctions de manipulation de la structure head    
            cls.bvt.BVTHead_SetOverlapOption.restype = c_int
            cls.bvt.BVTHead_SetOverlapOption.argtypes = [c_void_p]
            cls.bvt.BVTHead_GetOverlapOption.restype = c_int
            cls.bvt.BVTHead_GetOverlapOption.argtypes = [c_void_p]
            cls.bvt.BVTHead_GetHeadName.restype = c_int
            cls.bvt.BVTHead_GetHeadName.argtypes = [c_void_p,c_char_p,c_int]
            cls.bvt.BVTHead_SetRange.restype = c_int
            cls.bvt.BVTHead_SetRange.argtypes = [c_void_p,c_float,c_float]
            cls.bvt.BVTHead_GetStartRange.restype = c_float
            cls.bvt.BVTHead_GetStartRange.argtypes = [c_void_p]
            cls.bvt.BVTHead_GetStopRange.restype = c_float
            cls.bvt.BVTHead_GetStopRange.argtypes = [c_void_p]
            cls.bvt.BVTHead_GetMinimumRange.restype = c_float
            cls.bvt.BVTHead_GetMinimumRange.argtypes = [c_void_p]
            cls.bvt.BVTHead_GetMaximumRange.restype = c_float
            cls.bvt.BVTHead_GetMaximumRange.argtypes = [c_void_p]
            cls.bvt.BVTHead_GetFluidType.restype = c_int
            cls.bvt.BVTHead_GetFluidType.argtypes = [c_void_p]
            cls.bvt.BVTHead_SetFluidType.restype = c_int
            cls.bvt.BVTHead_SetFluidType.argtypes = [c_void_p,c_int]
            cls.bvt.BVTHead_GetSoundSpeed.restype = c_int
            cls.bvt.BVTHead_GetSoundSpeed.argtypes = [c_void_p]
            cls.bvt.BVTHead_SetSoundSpeed.restype = c_int
            cls.bvt.BVTHead_SetSoundSpeed.argtypes = [c_void_p]
            cls.bvt.BVTHead_GetGainAdjustment.restype = c_float
            cls.bvt.BVTHead_GetGainAdjustment.argtypes = [c_void_p,c_float]
            cls.bvt.BVTHead_SetGainAdjustment.restype = c_int
            cls.bvt.BVTHead_SetGainAdjustment.argtypes = [c_void_p,c_float]
            cls.bvt.BVTHead_GetTVGSlope.restype = c_float
            cls.bvt.BVTHead_GetTVGSlope.argtypes = [c_void_p]
            cls.bvt.BVTHead_SetTVGSlope.restype = c_int
            cls.bvt.BVTHead_SetTVGSlope.argtypes = [c_void_p,c_float]
            cls.bvt.BVTHead_GetCenterFreq.restype = c_int
            cls.bvt.BVTHead_GetCenterFreq.argtypes = [c_void_p]
            cls.bvt.BVTHead_GetPingCount.restype = c_int
            cls.bvt.BVTHead_GetPingCount.argtypes = [c_void_p]
            cls.bvt.BVTHead_GetPing.restype  = c_int
            cls.bvt.BVTHead_GetPing.argtypes  = [c_void_p,c_int,c_void_p]
            cls.bvt.BVTHead_PutPing.restype = c_int
            cls.bvt.BVTHead_PutPing.argtypes = [c_void_p,c_void_p]
            cls.bvt.BVTHead_SetImageRes.restype = c_int
            cls.bvt.BVTHead_SetImageRes.argtypes = [c_void_p,c_int]
            cls.bvt.BVTHead_SetRangeResolution.restype = c_int
            cls.bvt.BVTHead_SetRangeResolution.argtypes = [c_void_p,c_float]
            cls.bvt.BVTHead_SetImageReqSize.restype = c_int
            cls.bvt.BVTHead_SetImageReqSize.argtypes = [c_void_p,c_int,c_int]
            cls.bvt.BVTHead_SetXYImageSize.restype = c_int
            cls.bvt.BVTHead_SetXYImageSize.argtypes = [c_void_p,c_int,c_int]
            cls.bvt.BVTHead_SetRThetaImageWidth.restype = c_int
            cls.bvt.BVTHead_SetRThetaImageWidth.argtypes = [c_void_p,c_int]
            cls.bvt.BVTHead_SetRemoteBeamForming.restype = c_int
            cls.bvt.BVTHead_SetRemoteBeamForming.argtypes = [c_void_p,c_int]
            cls.bvt.BVTHead_SetRawDataSending.restype = c_int
            cls.bvt.BVTHead_SetRawDataSending.argtypes = [c_void_p,c_int]
            cls.bvt.BVTHead_SetRemoteImageForming.restype = c_int
            cls.bvt.BVTHead_SetRemoteImageForming.argtypes = [c_void_p,c_int]
            cls.bvt.BVTHead_SetImageType.restype = c_int
            cls.bvt.BVTHead_SetImageType.argtypes = [c_void_p,c_int]
            cls.bvt.BVTHead_GetImageFilterFlags.restype = c_int
            cls.bvt.BVTHead_GetImageFilterFlags.argtypes = [c_void_p]
            cls.bvt.BVTHead_SetImageFilterFlags.restype = c_int
            cls.bvt.BVTHead_SetImageFilterFlags.argtypes = [c_void_p,c_int]
            cls.bvt.BVTHead_GetImageProcessingMethod.restype = c_int
            cls.bvt.BVTHead_GetImageProcessingMethod.argtypes = [c_void_p]
            cls.bvt.BVTHead_GetImageCalibrationA.restype = c_int
            cls.bvt.BVTHead_GetImageCalibrationA.argtypes = [c_void_p]
            cls.bvt.BVTHead_SetImageCalibrationA.restype = c_int
            cls.bvt.BVTHead_SetImageCalibrationA.argtypes = [c_void_p,c_int]
            cls.bvt.BVTHead_GetImageCalibrationB.restype = c_int
            cls.bvt.BVTHead_GetImageCalibrationB.argtypes = [c_void_p]
            cls.bvt.BVTHead_SetImageCalibrationB.restype = c_int
            cls.bvt.BVTHead_SetImageCalibrationB.argtypes = [c_void_p,c_int]
            cls.bvt.BVTHead_DoAutoImageCalibration.restype = c_int
            cls.bvt.BVTHead_DoAutoImageCalibration.argtypes = [c_void_p,c_int,c_int]
            cls.bvt.BVTHead_GetAutoImageCalibrationStatus.restype = c_int
            cls.bvt.BVTHead_GetAutoImageCalibrationStatus.argtypes = [c_void_p,c_void_p,c_void_p]
            cls.bvt.BVTHead_SetRangeDataThreshold.restype = c_int
            cls.bvt.BVTHead_SetRangeDataThreshold.argtypes = [c_void_p,c_ushort]
            cls.bvt.BVTHead_SetTargetStartRange.restype = c_int
            cls.bvt.BVTHead_SetTargetStartRange.argtypes = [c_void_p,c_float]
            cls.bvt.BVTHead_SetTxEnable.restype = c_int
            cls.bvt.BVTHead_SetTxEnable.argtypes = [c_void_p,c_int]
            cls.bvt.BVTHead_PutMountingOrientation.restype = c_int
            cls.bvt.BVTHead_PutMountingOrientation.argtypes = [c_void_p,c_void_p]
            cls.bvt.BVTHead_GetMountingOrientationCopy.restype = c_int
            cls.bvt.BVTHead_GetMountingOrientationCopy.argtypes = [c_void_p,c_void_p]
            cls.bvt.BVTHead_PutAuxMountingOrientation.restype = c_int
            cls.bvt.BVTHead_PutAuxMountingOrientation.argtypes = [c_void_p,c_void_p]
            cls.bvt.BVTHead_GetAuxMountingOrientationCopy.restype = c_int
            cls.bvt.BVTHead_GetAuxMountingOrientationCopy.argtypes = [c_void_p,c_void_p]
            cls.bvt.BVTHead_SetMountType.restype = c_int
            cls.bvt.BVTHead_SetMountType.argtypes = [c_void_p,c_int]
            cls.bvt.BVTHead_GetMountType.restype = c_int
            cls.bvt.BVTHead_GetMountType.argtypes = [c_void_p]
            cls.bvt.BVTHead_SetMountSide.restype = c_int
            cls.bvt.BVTHead_SetMountSide.argtypes = [c_void_p,c_int]
            cls.bvt.BVTHead_GetMountSide.restype = c_int
            cls.bvt.BVTHead_GetMountSide.argtypes = [c_void_p]
            cls.bvt.BVTHead_SetMRUTimeOffset.restype = c_int
            cls.bvt.BVTHead_SetMRUTimeOffset.argtypes = [c_void_p,c_int]
            cls.bvt.BVTHead_GetMRUTimeOffset.restype = c_int
            cls.bvt.BVTHead_GetMRUTimeOffset.argtypes = [c_void_p]
            cls.bvt.BVTHead_SetPoleGPSBearing.restype = c_int
            cls.bvt.BVTHead_SetPoleGPSBearing.argtypes = [c_void_p,c_float,c_float]
            cls.bvt.BVTHead_GetPoleGPSBearing.restype = c_int
            cls.bvt.BVTHead_GetPoleGPSBearing.argtypes = [c_void_p,c_void_p,c_void_p]
            cls.bvt.BVTHead_SetPoleLandmarkBearing.restype = c_int
            cls.bvt.BVTHead_SetPoleLandmarkBearing.argtypes = [c_void_p,c_float]
            cls.bvt.BVTHead_GetPoleLandmarkBearing.restype = c_float
            cls.bvt.BVTHead_GetPoleGPSBearing.argtypes = [c_void_p]
            cls.bvt.BVTHead_SetHeadingOffset.restype = c_int
            cls.bvt.BVTHead_SetHeadingOffset.argtypes = [c_void_p,c_float]
            cls.bvt.BVTHead_GetHeadingOffset.restype = c_float
            cls.bvt.BVTHead_GetHeadingOffset.argtypes = [c_void_p]
            cls.bvt.BVTHead_setPanTiltAttributes.restype = c_int
            cls.bvt.BVTHead_setPanTiltAttributes.argtypes = [c_void_p,c_char_p,c_char_p,c_float]
            cls.bvt.BVTHead_getPanTiltManufacturer.restype = c_float
            cls.bvt.BVTHead_getPanTiltManufacturer.argtypes = [c_char_p]
            cls.bvt.BVTHead_getPanTiltModel.restype = c_float
            cls.bvt.BVTHead_getPanTiltModel.argtypes = [c_char_p]
            cls.bvt.BVTHead_getPanTiltElbowOffset.restype = c_float
            cls.bvt.BVTHead_getPanTiltElbowOffset.argtypes = [c_char_p]
            cls.bvt.BVTHead_GetPanTiltMountOffsets.restype = c_int
            cls.bvt.BVTHead_GetPanTiltMountOffsets.argtypes = [c_void_p,c_void_p,c_void_p,c_void_p,c_void_p,c_void_p]
            cls.bvt.BVTHead_SetPanTiltMountOffsets.restype = c_int
            cls.bvt.BVTHead_SetPanTiltMountOffsets.argtypes = [c_void_p,c_float,c_float,c_float,c_float,c_float]
            cls.bvt.BVTHead_PutPingIntoBytes.restype = c_int
            cls.bvt.BVTHead_PutPingIntoBytes.argtypes = [c_void_p,c_void_p,c_void_p]
            cls.bvt.BVTHead_GetPingFromBytes.restype  = c_int
            cls.bvt.BVTHead_GetPingFromBytes.argtypes  = [c_void_p,c_void_p,c_void_p,c_int]

            # fonctions de manipulation de la structure ping    
            cls.bvt.BVTPing_Destroy.restype = c_int
            cls.bvt.BVTPing_Destroy.argtypes = [c_void_p]
            cls.bvt.BVTPing_GetPingNumber.restype = c_int
            cls.bvt.BVTPing_GetPingNumber.argtype = [c_void_p]
            cls.bvt.BVTPing_GetHeadNumber.restype = c_int
            cls.bvt.BVTPing_GetHeadNumber.argtype = [c_void_p]
            cls.bvt.BVTPing_GetTimestamp.restype = c_double
            cls.bvt.BVTPing_GetTimestamp.argtypes = [c_void_p]
            cls.bvt.BVTPing_GetTimeZoneOffset.restype = c_int
            cls.bvt.BVTPing_GetTimeZoneOffset.argtypes = [c_void_p]
            cls.bvt.BVTPing_SetTimestamp.restype = c_int
            cls.bvt.BVTPing_SetTimestamp.argtypes = [c_void_p]
            cls.bvt.BVTPing_SetTimeZoneOffset.restype = c_int
            cls.bvt.BVTPing_SetTimeZoneOffset.argtypes = [c_void_p,c_int]
            cls.bvt.BVTPing_GetImage.restype = c_int
            cls.bvt.BVTPing_GetImage.argtypes = [c_void_p,c_void_p]
            cls.bvt.BVTPing_GetImageXY.restype = c_int
            cls.bvt.BVTPing_GetImageXY.argtypes = [c_void_p,c_void_p]
            cls.bvt.BVTPing_GetImageRTheta.restype = c_int
            cls.bvt.BVTPing_GetImageRTheta.argtypes = [c_void_p,c_void_p]
            cls.bvt.BVTPing_GetRangeData.restype = c_int
            cls.bvt.BVTPing_GetRangeData.argtypes = [c_void_p,c_void_p]
            cls.bvt.BVTPing_GetNavDataCopy.restype = c_int
            cls.bvt.BVTPing_GetNavDataCopy.argtypes = [c_void_p,c_void_p]
            cls.bvt.BVTPing_PutNavData.restype = c_int
            cls.bvt.BVTPing_PutNavData.argtypes = [c_void_p,c_void_p]
            cls.bvt.BVTPing_GetSonarPitchAngle.restype = c_float
            cls.bvt.BVTPing_GetSonarPitchAngle.argtypes = [c_void_p]
            cls.bvt.BVTPing_GetSonarRollAngle.restype = c_float
            cls.bvt.BVTPing_GetSonarRollAngle.argtypes = [c_void_p]

            # fonctions de gestion d'une image
            cls.bvt.BVTMagImage_Destroy.restype = c_int
            cls.bvt.BVTMagImage_Destroy.argtypes = [c_void_p]
            cls.bvt.BVTMagImage_GetHeight.restype = c_int
            cls.bvt.BVTMagImage_GetHeight.argtypes = [c_void_p]
            cls.bvt.BVTMagImage_GetWidth.restype = c_int
            cls.bvt.BVTMagImage_GetWidth.argtypes = [c_void_p]
            cls.bvt.BVTMagImage_GetRangeResolution.restype = c_double
            cls.bvt.BVTMagImage_GetRangeResolution.argtypes = [c_void_p]
            cls.bvt.BVTMagImage_GetBearingResolution.restype = c_double
            cls.bvt.BVTMagImage_GetBearingResolution.argtypes = [c_void_p]
            cls.bvt.BVTMagImage_GetOriginRow.restype = c_int
            cls.bvt.BVTMagImage_GetOriginRow.argtypes = [c_void_p]
            cls.bvt.BVTMagImage_GetOriginCol.restype = c_int
            cls.bvt.BVTMagImage_GetOriginCol.argtypes = [c_void_p]
            cls.bvt.BVTMagImage_GetPixelRange.restype = c_double
            cls.bvt.BVTMagImage_GetPixelRange.argtypes = [c_void_p,c_int,c_int]
            cls.bvt.BVTMagImage_GetPixelRelativeBearing.restype = c_double
            cls.bvt.BVTMagImage_GetPixelRelativeBearing.argtypes = [c_void_p,c_int,c_int]
            cls.bvt.BVTMagImage_GetFOVMinAngle.restype = c_int
            cls.bvt.BVTMagImage_GetFOVMinAngle.argtypes = [c_void_p]
            cls.bvt.BVTMagImage_GetFOVMaxAngle.restype = c_int
            cls.bvt.BVTMagImage_GetFOVMaxAngle.argtypes = [c_void_p]
            cls.bvt.BVTMagImage_GetPixel.restype = c_ushort
            cls.bvt.BVTMagImage_GetPixel.argtypes = [c_void_p,c_int,c_int]
            cls.bvt.BVTMagImage_GetRow.restype = c_ushort
            cls.bvt.BVTMagImage_GetRow.argtypes = [c_void_p,c_int]
            # le retour de GetBits est modifie par certaines fonctions
            cls.bvt.BVTMagImage_GetBits.restype = c_void_p
            cls.bvt.BVTMagImage_GetBits.argtypes = [c_void_p]
            cls.bvt.BVTMagImage_CopyBits.restype = c_int
            cls.bvt.BVTMagImage_CopyBits.argtypes = [c_void_p]
            cls.bvt.BVTMagImage_SavePGM.restype = c_int
            cls.bvt.BVTMagImage_SavePGM.argtypes = [c_void_p,c_char_p]
 

            # fonctions de manipulation de la structure NavData
            cls.bvt.BVTNavData_Create.restype = c_void_p
            cls.bvt.BVTNavData_Destroy.argtypes = [c_void_p]
            cls.bvt.BVTNavData_Clone.restype = c_int
            cls.bvt.BVTNavData_Clone.argtypes = [c_void_p,c_void_p]
            cls.bvt.BVTNavData_GetLatitude.restype = c_int
            cls.bvt.BVTNavData_GetLatitude.argtypes = [c_void_p,c_void_p]
            cls.bvt.BVTNavData_SetLatitude.restype = c_int
            cls.bvt.BVTNavData_SetLatitude.argtypes = [c_void_p,c_double]
            cls.bvt.BVTNavData_GetLongitude.restype = c_int
            cls.bvt.BVTNavData_GetLongitude.argtypes = [c_void_p,c_void_p]
            cls.bvt.BVTNavData_SetLongitude.restype = c_int
            cls.bvt.BVTNavData_SetLongitude.argtypes = [c_void_p,c_double]
            cls.bvt.BVTNavData_GetHorizontalPrecisionError.restype = c_int
            cls.bvt.BVTNavData_GetHorizontalPrecisionError.argtypes = [c_void_p,c_void_p]
            cls.bvt.BVTNavData_SetHorizontalPrecisionError.restype = c_int
            cls.bvt.BVTNavData_SetHorizontalPrecisionError.argtypes = [c_void_p,c_float]
            cls.bvt.BVTNavData_GetHeight.restype = c_int
            cls.bvt.BVTNavData_GetHeight.argtypes = [c_void_p,c_void_p]
            cls.bvt.BVTNavData_SetHeight.restype = c_int
            cls.bvt.BVTNavData_SetHeight.argtypes = [c_void_p,c_float]
            cls.bvt.BVTNavData_GetVerticalPrecisionError.restype = c_int
            cls.bvt.BVTNavData_GetVerticalPrecisionError.argtypes = [c_void_p,c_void_p]
            cls.bvt.BVTNavData_SetVerticalPrecisionError.restype = c_int
            cls.bvt.BVTNavData_SetVerticalPrecisionError.argtypes = [c_void_p,c_float]
            cls.bvt.BVTNavData_GetDepth.restype = c_int
            cls.bvt.BVTNavData_GetDepth.argtypes = [c_void_p,c_void_p]
            cls.bvt.BVTNavData_SetDepth.restype = c_int
            cls.bvt.BVTNavData_SetDepth.argtypes = [c_void_p,c_float]
            cls.bvt.BVTNavData_GetAltitude.restype = c_int
            cls.bvt.BVTNavData_GetAltitude.argtypes = [c_void_p,c_void_p]
            cls.bvt.BVTNavData_SetAltitude.restype = c_int
            cls.bvt.BVTNavData_SetAltitude.argtypes = [c_void_p,c_float]
            cls.bvt.BVTNavData_GetHeading.restype = c_int
            cls.bvt.BVTNavData_GetHeading.argtypes = [c_void_p,c_void_p]
            cls.bvt.BVTNavData_SetHeading.restype = c_int
            cls.bvt.BVTNavData_SetHeading.argtypes = [c_void_p,c_float]
            cls.bvt.BVTNavData_GetHeadingVelocity.restype = c_int
            cls.bvt.BVTNavData_GetHeadingVelocity.argtypes = [c_void_p,c_void_p]
            cls.bvt.BVTNavData_SetHeadingVelocity.restype = c_int
            cls.bvt.BVTNavData_SetHeadingVelocity.argtypes = [c_void_p,c_float]
            cls.bvt.BVTNavData_GetCourseOverGround.restype = c_int
            cls.bvt.BVTNavData_GetCourseOverGround.argtypes = [c_void_p,c_void_p]
            cls.bvt.BVTNavData_SetCourseOverGround.restype = c_int
            cls.bvt.BVTNavData_SetCourseOverGround.argtypes = [c_void_p,c_float]
            cls.bvt.BVTNavData_GetSpeedOverGround.restype = c_int
            cls.bvt.BVTNavData_GetSpeedOverGround.argtypes = [c_void_p,c_void_p]
            cls.bvt.BVTNavData_SetSpeedOverGround.restype = c_int
            cls.bvt.BVTNavData_SetSpeedOverGround.argtypes = [c_void_p,c_float]
            cls.bvt.BVTNavData_GetPitchAngle.restype = c_int
            cls.bvt.BVTNavData_GetPitchAngle.argtypes = [c_void_p,c_void_p]
            cls.bvt.BVTNavData_SetPitchAngle.restype = c_int
            cls.bvt.BVTNavData_SetPitchAngle.argtypes = [c_void_p,c_float]
            cls.bvt.BVTNavData_GetRollAngle.restype = c_int
            cls.bvt.BVTNavData_GetRollAngle.argtypes = [c_void_p,c_void_p]
            cls.bvt.BVTNavData_SetRollAngle.restype = c_int
            cls.bvt.BVTNavData_SetRollAngle.argtypes = [c_void_p,c_float]
            cls.bvt.BVTNavData_GetYawAngle.restype = c_int
            cls.bvt.BVTNavData_GetYawAngle.argtypes = [c_void_p,c_void_p]
            cls.bvt.BVTNavData_SetYawAngle.restype = c_int
            cls.bvt.BVTNavData_SetYawAngle.argtypes = [c_void_p,c_float]
            cls.bvt.BVTNavData_GetPitchRate.restype = c_int
            cls.bvt.BVTNavData_GetPitchRate.argtypes = [c_void_p,c_void_p]
            cls.bvt.BVTNavData_SetPitchRate.restype = c_int
            cls.bvt.BVTNavData_SetPitchRate.argtypes = [c_void_p,c_float]
            cls.bvt.BVTNavData_GetRollRate.restype = c_int
            cls.bvt.BVTNavData_GetRollRate.argtypes = [c_void_p,c_void_p]
            cls.bvt.BVTNavData_SetRollRate.restype = c_int
            cls.bvt.BVTNavData_SetRollRate.argtypes = [c_void_p,c_float]
            cls.bvt.BVTNavData_GetYawRate.restype = c_int
            cls.bvt.BVTNavData_GetYawRate.argtypes = [c_void_p,c_void_p]
            cls.bvt.BVTNavData_SetYawRate.restype = c_int
            cls.bvt.BVTNavData_SetYawRate.argtypes = [c_void_p,c_float]
            cls.bvt.BVTNavData_GetAccelerationX.restype = c_int
            cls.bvt.BVTNavData_GetAccelerationX.argtypes = [c_void_p,c_void_p]
            cls.bvt.BVTNavData_SetAccelerationX.restype = c_int
            cls.bvt.BVTNavData_SetAccelerationX.argtypes = [c_void_p,c_float]
            cls.bvt.BVTNavData_GetAccelerationY.restype = c_int
            cls.bvt.BVTNavData_GetAccelerationY.argtypes = [c_void_p,c_void_p]
            cls.bvt.BVTNavData_SetAccelerationY.restype = c_int
            cls.bvt.BVTNavData_SetAccelerationY.argtypes = [c_void_p,c_float]
            cls.bvt.BVTNavData_GetAccelerationZ.restype = c_int
            cls.bvt.BVTNavData_GetAccelerationZ.argtypes = [c_void_p,c_void_p]
            cls.bvt.BVTNavData_SetAccelerationZ.restype = c_int
            cls.bvt.BVTNavData_SetAccelerationZ.argtypes = [c_void_p,c_float]
            cls.bvt.BVTNavData_GetOffsetNorth.restype = c_int
            cls.bvt.BVTNavData_GetOffsetNorth.argtypes = [c_void_p,c_void_p]
            cls.bvt.BVTNavData_SetOffsetNorth.restype = c_int
            cls.bvt.BVTNavData_SetOffsetNorth.argtypes = [c_void_p,c_double]
            cls.bvt.BVTNavData_GetOffsetEast.restype = c_int
            cls.bvt.BVTNavData_GetOffsetEast.argtypes = [c_void_p,c_void_p]
            cls.bvt.BVTNavData_SetOffsetEast.restype = c_int
            cls.bvt.BVTNavData_SetOffsetEast.argtypes = [c_void_p,c_double]
            cls.bvt.BVTNavData_GetOffsetIsFromLatLongFlag.restype = c_int
            cls.bvt.BVTNavData_GetOffsetIsFromLatLongFlag.argtypes = [c_void_p,c_void_p]
            cls.bvt.BVTNavData_SetOffsetIsFromLatLongFlag.restype = c_int
            cls.bvt.BVTNavData_SetOffsetIsFromLatLongFlag.argtypes = [c_void_p,c_int]
            cls.bvt.BVTNavData_GetUserNavString.restype = c_char_p
            cls.bvt.BVTNavData_GetUserNavString.argtypes = [c_void_p]
            cls.bvt.BVTNavData_SetUserNavString.restype = c_int
            cls.bvt.BVTNavData_SetUserNavString.argtypes = [c_void_p,c_char_p]
            cls.bvt.BVTNavData_GetSource.restype = c_char_p
            cls.bvt.BVTNavData_GetSource.argtypes = [c_void_p]
            cls.bvt.BVTNavData_SetSource.restype = c_int
            cls.bvt.BVTNavData_SetSource.argtypes = [c_void_p,c_char_p]
            cls.bvt.BVTNavData_GetUTMLongitudeZone.restype = c_char_p
            cls.bvt.BVTNavData_GetUTMLongitudeZone.argtypes = [c_void_p]
            cls.bvt.BVTNavData_SetUTMLongitudeZone.restype = c_int
            cls.bvt.BVTNavData_SetUTMLongitudeZone.argtypes = [c_void_p,c_char_p]
            cls.bvt.BVTNavData_GetHeave.restype = c_int
            cls.bvt.BVTNavData_GetHeave.argtypes = [c_void_p,c_void_p]
            cls.bvt.BVTNavData_SetHeave.restype = c_int
            cls.bvt.BVTNavData_SetHeave.argtypes = [c_void_p,c_float]
            cls.bvt.BVTNavData_GetTimestamp.restype = c_int
            cls.bvt.BVTNavData_GetTimestamp.argtypes = [c_void_p,c_void_p]
            cls.bvt.BVTNavData_SetTimestamp.restype = c_int
            cls.bvt.BVTNavData_SetTimestamp.argtypes = [c_void_p,c_double]

            # fonctions de manipulation de la structure RangeData
            cls.bvt.BVTRangeData_GetCount.restype = c_int
            cls.bvt.BVTRangeData_GetCount.argtypes = [c_void_p]
            cls.bvt.BVTRangeData_GetRangeResolution.restype = c_double
            cls.bvt.BVTRangeData_GetRangeResolution.argtypes = [c_void_p]
            cls.bvt.BVTRangeData_GetBearingResolution.restype = c_double
            cls.bvt.BVTRangeData_GetBearingResolution.argtypes = [c_void_p]
            cls.bvt.BVTRangeData_GetFOVMinAngle.restype = c_float
            cls.bvt.BVTRangeData_GetFOVMinAngle.argtypes = [c_void_p]
            cls.bvt.BVTRangeData_GetFOVMaxAngle.restype = c_float
            cls.bvt.BVTRangeData_GetFOVMaxAngle.argtypes = [c_void_p]
            cls.bvt.BVTRangeData_CopyRangeValues.restype = c_int
            cls.bvt.BVTRangeData_CopyRangeValues.argtypes = [c_void_p,c_void_p,c_int]
            cls.bvt.BVTRangeData_GetRangeValue.restype = c_float
            cls.bvt.BVTRangeData_GetRangeValue.argtypes = [c_void_p]
            cls.bvt.BVTRangeData_GetIntensityValue.restype = c_float
            cls.bvt.BVTRangeData_GetIntensityValue.argtypes = [c_void_p]
            cls.bvt.BVTRangeData_GetBearingValue.restype = c_float
            cls.bvt.BVTRangeData_GetBearingValue.argtypes = [c_void_p]
            cls.bvt.BVTRangeData_GetColorImagePixelX.restype = c_int
            cls.bvt.BVTRangeData_GetColorImagePixelX.argtypes = [c_void_p,c_int,c_void_p]
            cls.bvt.BVTRangeData_GetColorImagePixelY.restype = c_int
            cls.bvt.BVTRangeData_GetColorImagePixelY.argtypes = [c_void_p,c_int,c_void_p]

            # fonctions de manipulation de la structure Orientation

class BlueviewRangeData(BlueviewCore):
    MAX_RANGE = 999
    nan = float('nan')

    def __init__(self,rangeData):
        self.rangeData = rangeData
        self.count = self.bvt.BVTRangeData_GetCount(self.rangeData)
        self.range = np.zeros((self.count,))
        self.angle = np.zeros((self.count,))
        self.intensity = np.zeros((self.count,))
        for k in range(self.count):
            self.range[k] = self.bvt.BVTRangeData_GetRangeValue(self.rangeData,k) 
            self.angle[k] = self.bvt.BVTRangeData_GetBearingValue(self.rangeData,k)
            self.intensity[k] = self.bvt.BVTRangeData_GetIntensityValue(self.rangeData,k)
        self.range = np.where(self.range < self.MAX_RANGE,self.range,self.nan)
    
    def __str__(self):
        s = 'count: %d\n' % (self.count,)
        return s

    def isEmpty(self):
        return np.all(np.isnan(self.range))

    def plot(self):
        pylab.subplot(3,1,1)
        pylab.plot(self.range,'b.')
        pylab.grid()
        pylab.legend(['range'])
        pylab.subplot(3,1,2)
        pylab.plot(self.angle,'b.')
        pylab.grid()
        pylab.legend(['angle'])
        pylab.subplot(3,1,3)
        pylab.plot(self.intensity,'b.')
        pylab.grid()
        pylab.legend(['intensité'])
        pylab.show()

class BlueviewNavData(BlueviewCore):
    def __init__(self,navData = None):
        self.navData = navData
        if navData == None: self.navData = self.bvt.BVTNavData_Create()
    
    def __del__(self):
        if self.navData != None: self.bvt.BVTNavData_Destroy(self.navData)

    def setNavInfo(self,navDict):
        pass

    def getLongitude(self,sign = 1.0):
        d = c_double()
        ret = self.bvt.BVTNavData_GetLongitude(self.navData,byref(d))
        if ret != 0: raise BlueviewException(self.bvt,ret)
        return d.value * sign

    def setLongitude(self,longitude,sign = 1.0):
        ret = self.bvt.BVTNavData_SetLongitude(self.navData,longitude)
        if ret != 0: raise BlueviewException(self.bvt,ret)

    def getLatitude(self,sign = 1.0):
        d = c_double()
        ret = self.bvt.BVTNavData_GetLatitude(self.navData,byref(d))
        if ret != 0: raise BlueviewException(self.bvt,ret)
        return d.value * sign

    def setLatitude(self,latitude,sign = 1.0):
        ret = self.bvt.BVTNavData_SetLatitude(self.navData,latitude)
        if ret != 0: raise BlueviewException(self.bvt,ret)
    
    def getHorizontalPrecisionError(self):
        f = c_float()
        ret = self.bvt.BVTNavData_GetHorizontalPrecisionError(self.navData,byref(f))
        if ret != 0: raise BlueviewException(self.bvt,ret)
        return f.value

    def setHorizontalPrecisionError(self,error):
        ret = self.bvt.BVTNavData_SetHorizontalPrecisionError(self.navData,error)
        if ret != 0: raise BlueviewException(self.bvt,ret)
    
    def getHeight(self,sign = 1.0):
        f = c_float()
        ret = self.bvt.BVTNavData_GetHeight(self.navData,byref(f))
        if ret != 0: raise BlueviewException(self.bvt,ret)
        return f.value * sign

    def setHeight(self,height,sign = 1.0):
        ret = self.bvt.BVTNavData_SetHeight(self.navData,height * sign)
        if ret != 0: raise BlueviewException(self.bvt,ret)

    def getVerticalPrecisionError(self):
        f = c_float()
        ret = self.bvt.BVTNavData_GetVerticalPrecisionError(self.navData,byref(f))
        if ret != 0: raise BlueviewException(self.bvt,ret)
        return f.value

    def getVerticalPrecisionError(self,error):
        ret = self.bvt.BVTNavData_GetHorizontalPrecisionError(self.navData,error)
        if ret != 0: raise BlueviewException(self.bvt,ret)

    def getDepth(self,sign = 1.0):
        f = c_float()
        ret = self.bvt.BVTNavData_GetDepth(self.navData,byref(f))
        if ret != 0: raise BlueviewException(self.bvt,ret)
        return f.value * sign

    def setDepth(self,depth,sign = 1.0):
        ret = self.bvt.BVTNavData_SetDepth(self.navData,depth * sign)
        if ret != 0: raise BlueviewException(self.bvt,ret)

    def getAltitude(self,sign = 1.0):
        f = c_float()
        ret = self.bvt.BVTNavData_GetAltitude(self.navData,byref(f))
        if ret != 0: raise BlueviewException(self.bvt,ret)
        return f.value * sign

    def setAltitude(self,altitude,sign = 1.0):
        ret = self.bvt.BVTNavData_SetAltitude(self.navData,altitude * sign)
        if ret != 0: raise BlueviewException(self.bvt,ret)

    def getHeading(self,sign = 1.0):
        f = c_float()
        ret = self.bvt.BVTNavData_GetHeading(self.navData,byref(f))
        if ret != 0: raise BlueviewException(self.bvt,ret)
        return f.value * sign

    def setHeading(self,heading,sign = 1.0):
        ret = self.bvt.BVTNavData_SetHeading(self.navData,heading * sign)
        if ret != 0: raise BlueviewException(self.bvt,ret)

    def getHeadingVelocity(self,sign = 1.0):
        f = c_float()
        ret = self.bvt.BVTNavData_GetHeadingVelocity(self.navData,byref(f))
        if ret != 0: raise BlueviewException(self.bvt,ret)
        return f.value * sign

    def setHeadingVelocity(self,value,sign = 1.0):
        ret = self.bvt.BVTNavData_SetHeadingVelocity(self.navData,value * sign)
        if ret != 0: raise BlueviewException(self.bvt,ret)

    def getCourseOverGround(self,sign = 1.0):
        f = c_float()
        ret = self.bvt.BVTNavData_GetCourseOverGround(self.navData,byref(f))
        if ret != 0: raise BlueviewException(self.bvt,ret)
        return f.value * sign

    def setCourseOverGround(self,value,sign = 1.0):
        ret = self.bvt.BVTNavData_SetCourseOverGround(self.navData,value * sign)
        if ret != 0: raise BlueviewException(self.bvt,ret)

    def getSpeedOverGround(self,sign = 1.0):
        f = c_float()
        ret = self.bvt.BVTNavData_GetSpeedOverGround(self.navData,byref(f))
        if ret != 0: raise BlueviewException(self.bvt,ret)
        return f.value * sign

    def setSpeedOverGround(self,value,sign = 1.0):
        ret = self.bvt.BVTNavData_SetSpeedOverGround(self.navData,value * sign)
        if ret != 0: raise BlueviewException(self.bvt,ret)

    def getPitchAngle(self,sign = 1.0):
        f = c_float()
        ret = self.bvt.BVTNavData_GetPitchAngle(self.navData,byref(f))
        if ret != 0: raise BlueviewException(self.bvt,ret)
        return f.value * sign

    def setPitchAngle(self,value,sign = 1.0):
        ret = self.bvt.BVTNavData_SetPitchAngle(self.navData,value * sign)
        if ret != 0: raise BlueviewException(self.bvt,ret)

    def getRollAngle(self,sign = 1.0):
        f = c_float()
        ret = self.bvt.BVTNavData_GetRollAngle(self.navData,byref(f))
        if ret != 0: raise BlueviewException(self.bvt,ret)
        return f.value * sign

    def setRollAngle(self,value,sign = 1.0):
        ret = self.bvt.BVTNavData_SetRollAngle(self.navData,value * sign)
        if ret != 0: raise BlueviewException(self.bvt,ret)

    def getYawAngle(self,sign = 1.0):
        f = c_float()
        ret = self.bvt.BVTNavData_GetYawAngle(self.navData,byref(f))
        if ret != 0: raise BlueviewException(self.bvt,ret)
        return f.value * sign

    def setYawAngle(self,value,sign = 1.0):
        ret = self.bvt.BVTNavData_SetYawAngle(self.navData,value * sign)
        if ret != 0: raise BlueviewException(self.bvt,ret)

    def getPitchRate(self,sign = 1.0):
        f = c_float()
        ret = self.bvt.BVTNavData_GetPitchRate(self.navData,byref(f))
        if ret != 0: raise BlueviewException(self.bvt,ret)
        return f.value * sign

    def setPitchRate(self,value,sign = 1.0):
        ret = self.bvt.BVTNavData_SetPitchRate(self.navData,value * sign)
        if ret != 0: raise BlueviewException(self.bvt,ret)

    def getRollRate(self,sign = 1.0):
        f = c_float()
        ret = self.bvt.BVTNavData_GetRollRate(self.navData,byref(f))
        if ret != 0: raise BlueviewException(self.bvt,ret)
        return f.value * sign

    def setRollRate(self,value,sign = 1.0):
        ret = self.bvt.BVTNavData_SetRollRate(self.navData,value * sign)
        if ret != 0: raise BlueviewException(self.bvt,ret)

    def getYawRate(self,sign = 1.0):
        f = c_float()
        ret = self.bvt.BVTNavData_GetYawRate(self.navData,byref(f))
        if ret != 0:
            raise BlueviewException(self.bvt,ret)
        return f.value * sign

    def setYawRate(self,value,sign = 1.0):
        ret = self.bvt.BVTNavData_SetYawRate(self.navData,value * sign)
        if ret != 0:
            raise BlueviewException(self.bvt,ret)

    def getAccelerationX(self,sign = 1.0):
        f = c_float()
        ret = self.bvt.BVTNavData_GetAccelerationX(self.navData,byref(f))
        if ret != 0:
            raise BlueviewException(self.bvt,ret)
        return f.value * sign

    def setAccelerationX(self,value,sign = 1.0):
        ret = self.bvt.BVTNavData_SetAccelerationX(self.navData,value * sign)
        if ret != 0:
            raise BlueviewException(self.bvt,ret)

    def getAccelerationY(self,sign = 1.0):
        f = c_float()
        ret = self.bvt.BVTNavData_GetAccelerationX(self.navData,byref(f))
        if ret != 0:
            raise BlueviewException(self.bvt,ret)
        return f.value * sign

    def setAccelerationY(self,value,sign = 1.0):
        ret = self.bvt.BVTNavData_SetAccelerationX(self.navData,value * sign)
        if ret != 0:
            raise BlueviewException(self.bvt,ret)

    def getAccelerationZ(self,sign = 1.0):
        f = c_float()
        ret = self.bvt.BVTNavData_GetAccelerationX(self.navData,byref(f))
        if ret != 0:
            raise BlueviewException(self.bvt,ret)
        return f.value * sign

    def setAccelerationZ(self,value,sign = 1.0):
        ret = self.bvt.BVTNavData_SetAccelerationX(self.navData,value * sign)
        if ret != 0:
            raise BlueviewException(self.bvt,ret)

    def getOffsetNorth(self,sign = 1.0):
        d = c_double()
        ret = self.bvt.BVTNavData_GetOffsetNorth(self.navData,byref(d))
        if ret != 0:
            raise BlueviewException(self.bvt,ret)
        return d.value * sign

    def setOffsetNorth(self,value,sign = 1.0):
        ret = self.bvt.BVTNavData_SetOffsetNorth(self.navData,value * sign)
        if ret != 0:
            raise BlueviewException(self.bvt,ret)

    def getOffsetEast(self,sign = 1.0):
        d = c_double()
        ret = self.bvt.BVTNavData_GetOffsetEast(self.navData,byref(d))
        if ret != 0:
            raise BlueviewException(self.bvt,ret)
        return d.value * sign

    def setOffsetEast(self,value,sign = 1.0):
        ret = self.bvt.BVTNavData_SetOffsetEast(self.navData,value * sign)
        if ret != 0:
            raise BlueviewException(self.bvt,ret)

    def getOffsetIsFromLatLongFlag(self):
        i = c_int()
        ret = self.bvt.BVTNavData_GetOffsetIsFromLatLongFlag(self.navData,byref(i))
        if ret != 0:
            raise BlueviewException(self.bvt,ret)
        return bool(i.value)

    def setOffsetIsFromLatLongFlag(self,value):
        ret = self.bvt.BVTNavData_SetOffsetIsFromLatLongFlag(self.navData,int(value))
        if ret != 0:
            raise BlueviewException(self.bvt,ret)

    def getUserNavString(self):
        #return self.bvt.BVTNavData_GetUserNavString(self.navData).value
        return self.bvt.BVTNavData_GetUserNavString(self.navData)

    def setUserNavString(self,value):
        ret = self.bvt.BVTNavData_SetUserNavString(self.navData,c_char_p(value))
        if ret != 0:
            raise BlueviewException(self.bvt,ret)

    def getSource(self):
        return self.bvt.BVTNavData_GetSource(self.navData).value

    def setSource(self,value):
        ret = self.bvt.BVTNavData_SetSource(self.navData,c_char_p(value))
        if ret != 0:
            raise BlueviewException(self.bvt,ret)

    def getUTMLongitudeZone(self):
        return self.bvt.BVTNavData_GetUTMLongitudeZone(self.navData).value

    def setUTMLongitudeZone(self,value):
        ret = self.bvt.BVTNavData_SetUTMLongitudeZone(self.navData,c_char_p(value))
        if ret != 0:
            raise BlueviewException(self.bvt,ret)

    def getHeave(self,sign = 1.0):
        f = c_float()
        ret = self.bvt.BVTNavData_GetHeave(self.navData,byref(f))
        if ret != 0:
            raise BlueviewException(self.bvt,ret)
        return f.value * sign

    def setHeave(self,value,sign = 1.0):
        ret = self.bvt.BVTNavData_SetHeave(self.navData,value * sign)
        if ret != 0:
            raise BlueviewException(self.bvt,ret)

    def getTimestamp(self):
        d = c_double()
        ret = self.bvt.BVTNavData_GetTimestamp(self.navData,byref(d))
        if ret != 0:
            raise BlueviewException(self.bvt,ret)
        return d.value

    def setTimestamp(self,value):
        ret = self.bvt.BVTNavData_SetTimestamp(self.navData,value)
        if ret != 0:
            raise BlueviewException(self.bvt,ret)

class BlueviewPing(BlueviewCore):
    """
    """
    def __init__(self,ping,rhoThetaImage = True):
        self.ping = ping
        self.index = self.bvt.BVTPing_GetPingNumber(self.ping)
        self.timestamp = self.bvt.BVTPing_GetTimestamp(self.ping)
        #self.pitch = self.bvt.BVTPing_GetSonarPitchAngle(self.ping)
        #self.roll = self.bvt.BVTPing_GetSonarRollAngle(self.ping)
        self.rhoThetaImage = rhoThetaImage

    def __del__(self):
        if self.ping != None:
            self.bvt.BVTPing_Destroy(self.ping)

    def __str__(self):
        s = 'Ping Index: %d\n' % (self.index,)
        s += 'Ping Timestamp: %f\n' % (self.timestamp,)
        #s += 'Ping Pitch: %f\n' % (self.pitch,)
        #s += 'Ping Roll: %f\n' % (self.roll,)
        return s

    def getTimestamp(self):
        return self.bvt.BVTPing_GetTimestamp(self.ping)

    def getNavData(self):
        navData = c_void_p(self.bvt.BVTNavData_Create())
        ret = self.bvt.BVTPing_GetNavDataCopy(self.ping,byref(navData))
        if ret != 0:
            if ret == 16000:
                return None
            else:
                raise BlueviewException(self.bvt,ret)
        return BlueviewNavData(navData)

    def putNavData(self,navData):
        """
        navData: objet de la classe BlueviewNavData
        """
        ret = self.bvt.BVTPing_PutNavData(self.ping,navData.navData)
        if ret != 0: raise BlueviewException(self.bvt,ret)

    def getRangeData(self):
        rangeData = c_void_p()
        ret = self.bvt.BVTPing_GetRangeData(self.ping,byref(rangeData))
        if ret != 0:
            raise BlueviewException(self.bvt,ret)
        return BlueviewRangeData(rangeData)

    def getMagImage(self):
        magImage = c_void_p() 
        ret = self.bvt.BVTPing_GetImage(self.ping,byref(magImage))
        if ret != 0:
            raise BlueviewException(self.bvt,ret)
        return BlueviewMagImage(magImage,rhoThetaImage = self.rhoThetaImage)

class BlueviewHead(BlueviewCore):
    def __init__(self, parent_sonar, head_ptr):
        self.sonar = parent_sonar
        self.head = head_ptr
        self.bvt = parent_sonar.bvt # Access to BVT symbols

        # SDK Level Override: Automatically set sound speed to 1495 m/s
        # (Commented out to prevent shape mismatch with the 1245-row normalization matrix)
        # try:
        #     ret = self.bvt.BVTHead_SetSoundSpeed(self.head, 1495)
        #     if ret == 0:
        #         print("[SDK Override] Successfully set sound speed to 1495 m/s")
        #     else:
        #         print(f"[SDK Override] Failed to set sound speed (SDK error code: {ret})")
        # except Exception as e:
        #     print(f"[SDK Override] Exception while setting sound speed: {e}")

    def getPingCount(self):
        return self.bvt.BVTHead_GetPingCount(self.head)

    def getPing(self, index):
        ping = c_void_p()
        ret = self.bvt.BVTHead_GetPing(self.head, index, byref(ping))
        if ret != 0: raise BlueviewException(self.bvt, ret)
        return BlueviewPing(ping, rhoThetaImage=self.sonar.rhoThetaImage)

    def getStartRange(self):
        return self.bvt.BVTHead_GetStartRange(self.head)

    def getStopRange(self):
        return self.bvt.BVTHead_GetStopRange(self.head)

class BlueviewDummySonar(BlueviewCore):
    """
    Cette classe ne peut pas etre utilisee telle quelle
    """
    IMAGE_FILTERFLAG_NONE = 0
    IMAGE_FILTERFLAG_MEAN3X3 = 2
    IMAGE_FILTERFLAG_MEAN9X2 = 16

    imageFilterFlag = {
        'IMAGE_FILTERFLAG_NONE': IMAGE_FILTERFLAG_NONE,
        'IMAGE_FILTERFLAG_MEAN3X3': IMAGE_FILTERFLAG_MEAN3X3,
        'IMAGE_FILTERFLAG_MEAN9X2': IMAGE_FILTERFLAG_MEAN9X2
    }

    def __init__(self):
        self.sonar = None
        self.sonarType = None
        self.sonarName = None
        self.headCount = None
        self.head = None
        self.headIndex = None
        self.headId = None
        self.headName = None
        self.serialNumber = None
        self.sonar = self.bvt.BVTSonar_Create()

    def getHeadCount(self):
        return self.bvt.BVTSonar_GetHeadCount(self.sonar)

    def open(self, type, url):
        """ Open method for manual connection """
        ret = self.bvt.BVTSonar_Open(self.sonar, type, url)
        if ret != 0:
            raise BlueviewException(self.bvt, ret)

    def __del__(self):
        if self.sonar != None:
            self.bvt.BVTSonar_Destroy(self.sonar)

    def __str__(self):
        if self.sonar == None:
            return 'Empty Sonar'
        s = ''
        if self.sonarType != None:
            s += 'Sonar Type: %s\n' % (str(self.sonarType),)
        if self.sonarName != None:
            s += 'Sonar Name: %s\n' % (str(self.sonarName),)
        if self.headCount != None:
            s += 'Sonar Head Count: %d\n' % (self.headCount,)
        if self.head != None:
            if self.headIndex != None:
                s += 'Head Index: %d\n' % (self.headIndex,)
            if self.headId != None:
                s += 'Head Id: %d\n' % (self.headId,)
            if self.headName != None:
                s += 'Head Name: %s\n' % (self.headName,)
        return s

    def close(self):
        if self.sonar != None:
            # BVTSonar_Destroy libere la structure Head
            self.bvt.BVTSonar_Destroy(self.sonar)
            self.sonar = None
            self.head = None

    def getHead(self, headIndex):
        head_ptr = c_void_p()
        ret = self.bvt.BVTSonar_GetHead(self.sonar, headIndex, byref(head_ptr))
        if ret == 0:
            self.head = head_ptr
            self.headIndex = headIndex
            return BlueviewHead(self, head_ptr)
        return None

    def searchHead(self):
        # le numero de la tete peut etre 0 ou 1 selon le sonar
        for headIndex in [0, 1]:
            head_obj = self.getHead(headIndex)
            if head_obj is not None:
                return head_obj
        raise BlueviewException(self.bvt, 1) # Fallback error

    def getSonarInfo(self):
        # type du sonar
        cstr = create_string_buffer(80)
        ret = self.bvt.BVTSonar_GetSonarTypeAsString(self.sonar,cstr,80)
        if ret != 0:
            raise BlueviewException(self.bvt,ret)
        self.sonarType = cstr.value
        # nom du sonar
        cstr = create_string_buffer(80)
        ret = self.bvt.BVTSonar_GetSonarName(self.sonar,cstr,80)
        if ret != 0:
            raise BlueviewException(self.bvt,ret)
        self.sonarName = cstr.value
        self.headCount = self.bvt.BVTSonar_GetHeadCount(self.sonar) 
        cstr = create_string_buffer(80)
        ret = self.bvt.BVTSonar_GetSerialNumber(self.sonar,cstr,80)
        if ret != 0:
            raise BlueviewException(self.bvt,ret)
        self.serialNumber = cstr.value
        # informations sur la tete sonar
        self.headId = self.bvt.BVTHead_GetHeadID(self.head)
        # nom de la tete sonar
        cstr = create_string_buffer(80)
        ret = self.bvt.BVTHead_GetHeadName(self.head,cstr,80)
        if ret != 0:
            raise BlueviewException(self.bvt,ret)
        self.headName = cstr.value

    def getPing(self,index = -1):
        ping = c_void_p()
        ret = self.bvt.BVTHead_GetPing(self.head,index,byref(ping))
        if ret != 0:
            raise BlueviewException(self.bvt,ret)
        return BlueviewPing(ping)

    def setRangeDataThreshold(self,noiseThreshold):
        ret = self.bvt.BVTHead_SetRangeDataThreshold(self.head,noiseThreshold)
        if ret != 0:
            raise BlueviewException(self.bvt,ret)

    def setTargetStartRange(self,startRange):
        ret = self.bvt.BVTHead_SetTargetStartRange(self.head,startRange)
        if ret != 0:
            raise BlueviewException(self.bvt,ret)
    
    def setImageFilterFlags(self,filterFlags):
        ret = self.bvt.BVTHead_SetImageFilterFlags(self.head,filterFlags)
        if ret != 0:
            raise BlueviewException(self.bvt,ret)

    def setImageCalibrationA(self,calibrationValue):
        ret = self.bvt.BVTHead_SetImageCalibrationA(self.head,calibrationValue)
        if ret != 0:
            raise BlueviewException(self.bvt,ret)

    def getImageCalibrationA(self):
        return self.bvt.BVTHead_GetImageCalibrationA(self.head)

    def setImageCalibrationB(self,calibrationValue):
        ret = self.bvt.BVTHead_SetImageCalibrationB(self.head,calibrationValue)
        if ret != 0:
            raise BlueviewException(self.bvt,ret)

    def getImageCalibrationB(self):
        return self.bvt.BVTHead_GetImageCalibrationB(self.head)

    def setImageType(self,imageType = BlueviewCore.BVTHEAD_IMAGE_RTHETA):
        ret = self.bvt.BVTHead_SetImageType(self.head,imageType)
        if ret!= 0:
            raise BlueviewException(self.bvt,ret)

    def setRanges(self,start = None,stop = None):
        # lire les valeurs actuelles
        startRange = self.bvt.BVTHead_GetStartRange(self.head)
        stopRange = self.bvt.BVTHead_GetStopRange(self.head)
        if start != None:
            startRange = float(start)
        if stop != None:
            stopRange = float(stop)
        # dans la doc
        method = self.bvt.BVTHead_GetImageProcessingMethod(self.head)
        if method == self.BVTHEAD_IMAGE_PROCESSING_METHOD_B:
            startRange = 0.0
        ret = self.bvt.BVTHead_SetRange(self.head,startRange,stopRange)
        if ret != 0:
            raise BlueviewException(self.bvt,ret)

    def getSoundSpeed(self):
        return self.bvt.BVTHead_GetSoundSpeed(self.head)

    def getCenterFreq(self):
        return self.bvt.BVTHead_GetCenterFreq(self.head)

class BlueviewSonar(BlueviewDummySonar):
    """ """
    def __init__(self,url,headIndex = None,rhoThetaImage = True):
        # création de la structure sonar
        super(BlueviewSonar,self).__init__()
        self.rhoThetaImage = rhoThetaImage
        self.url = url
        #
        ret = self.bvt.BVTSonar_Open(self.sonar,b'NET',bytes(self.url,'ascii'))
        if ret != 0: raise BlueviewException(self.bvt,ret)
        # lire le type de sonar Blueview
        sonarType = create_string_buffer(80)
        ret = self.bvt.BVTSonar_GetSonarTypeAsString(self.sonar,sonarType,80)
        if ret != 0: raise BlueviewException(self.bvt,ret)
        self.sonarType = sonarType.value
        # initialise une tête
        self.headIndex = headIndex
        self.getHead(headIndex)
        #
        self.rhoThetaImage = rhoThetaImage
        if rhoThetaImage:
            self.setImageType(self.BVTHEAD_IMAGE_RTHETA)
        else:
            self.setImageType(self.BVTHEAD_IMAGE_XY)
        self.pingNo = 0
        #
        self.recorder = None

    def getCenterFreq(self):
        """
        Renvoie la frequence centrale du sonar en Hertz dans un entier
        """
        return self.bvt.BVTHead_GetCenterFreq(self.head)

    def setRange(self,start,stop):
        ret = self.bvt.BVTHead_SetRange(self.head,start,stop)
        if ret != 0: raise BlueviewException(self.bvt,ret)

    def setSoundSpeed(self,soundSpeed):
        ret = self.bvt.BVTHead_SetSoundSpeed(self.head,soundSpeed)
        if ret != 0: raise BlueviewException(self.bvt,ret)

    def ping(self):
        """ """
        ping = c_void_p()
        ret = self.bvt.BVTHead_GetPing(self.head,-1,byref(ping))
        if ret != 0: raise BlueviewException(self.bvt,ret)
        self.pingNo += 1
        return BlueviewPing(ping,self.rhoThetaImage)

    def startRecord(self,filename):
        """ """
        self.recorder = BlueviewSonFileWriter(filename,self,self.headIndex)

    def stopRecord(self):
        """ """
        self.recorder.close()

    def record(self,ping):
        """ """
        self.recorder.putPing(ping)

class BlueviewSonFileReader(BlueviewDummySonar):
    """
    """
    def __init__(self,filename,headIndex = None,rhoThetaImage = True):
        self.pingCount = None
        super(BlueviewSonFileReader,self).__init__()
        ret = self.bvt.BVTSonar_Open(self.sonar,b'FILE',filename.encode())
        if ret != 0:
            raise BlueviewException(self.bvt,ret)

        if headIndex == None:
            self.searchHead()
        else:
            head_obj = self.getHead(headIndex)
            if head_obj is None:
                raise Exception("Failed to get head")

        self.getSonarInfo()

        self.rhoThetaImage = rhoThetaImage
        if rhoThetaImage:
            self.setImageType(self.BVTHEAD_IMAGE_RTHETA)
        else:
            self.setImageType(self.BVTHEAD_IMAGE_XY)

        self.pingCount = self.bvt.BVTHead_GetPingCount(self.head)
        self.currentPing = 0
        #print 'Calibration:'
        #print (self.getImageCalibrationA(),self.getImageCalibrationB())

    def __iter__(self):
        return self

    def __str__(self):
        s = super(BlueviewSonFileReader,self).__str__()
        if self.filename != None:
            s += 'filename: %s\n' % (self.filename,)
        if self.pingCount != None:
            s += 'Ping Count: %d\n' % (self.pingCount,)
        return s

    def __next__(self):
        if self.currentPing >= self.pingCount:
            self.currentPing = 0
            raise StopIteration
        ping = self.getPing(self.currentPing)
        self.currentPing += 1
        return ping

class BlueviewSonFileWriter(BlueviewDummySonar):
    """
    """
    def __init__(self,filename,inSonar,headIndex):
        """
        filename: chemin et nom de fichier
        inSonar: objet dont la classe derive de BlueviewDummySonar
        """
        self.filename = filename
        super(BlueviewSonFileWriter,self).__init__()
        ret = self.bvt.BVTSonar_CreateFile(self.sonar,filename.encode(),inSonar.sonar,''.encode())
        if ret != 0: raise BlueviewException(self.bvt,ret)
        self.getHead(headIndex)

    def putPing(self,ping):
        """
        ping: objet de la classe BlueviewPing
        """
        ret = self.bvt.BVTHead_PutPing(self.head,ping.ping)
        if ret != 0: raise BlueviewException(self.bvt,ret)

class BlueviewMagImage(BlueviewCore):
    """
    """

    def __init__(self,magImage,rhoThetaImage = True,copy = False):
        self.magImage = magImage
        self.height = self.bvt.BVTMagImage_GetHeight(self.magImage)
        self.width = self.bvt.BVTMagImage_GetWidth(self.magImage)
        self.shape = (self.height,self.width)
        ptrType = ndpointer(dtype = np.uint16, flags = 'C',shape = self.shape)
        self.bvt.BVTMagImage_GetBits.restype = ptrType
        self.pixels = self.bvt.BVTMagImage_GetBits(self.magImage)
        self.rhoThetaImage = rhoThetaImage
        self.bvt = BlueviewCore.bvt # Access to BVT symbols for the driver
        if copy == True:
            self.copyFromBlueviewBuffer()
            #self.normalizeToOne()
        #print (self.getRangeResolution(),self.getBearingResolution())

    def __del__(self):
        if self.magImage != None:
            self.bvt.BVTMagImage_Destroy(self.magImage)
            self.magImage = None

    def copyFromBlueviewBuffer(self):
        if type(self.pixels) != type(None):
            self.pixels = self.pixels.astype(dtype = np.float64)

    def normalizeToOne(self):
        self.pixels /= 2**16

    def plot(self,dB = False,transpose = False):
        pix = self.pixels
        if transpose:
            pix = self.pixels.T 
        if dB:
            pylab.imshow(20*np.log10(pix))
        else:
            pylab.imshow(pix)
        pylab.show()

    def getWidth(self):
        return self.width

    def getHeight(self):
        return self.height

    def getBits(self):
        return self.pixels.ctypes.data

    def getPixelBearing(self,lig,col):
        return self.bvt.BVTMagImage_GetPixelRelativeBearing(self.magImage,lig,col)
    def getBearingResolution(self):
        return self.bvt.BVTMagImage_GetBearingResolution(self.magImage)

    def getRangeResolution(self):
        return self.bvt.BVTMagImage_GetRangeResolution(self.magImage)

    def isRhoTheta(self):
        return self.rhoThetaImage

    def getPixelRange(self,row,col):
        return self.bvt.BVTMagImage_GetPixelRange(self.magImage,row,col)

    def getRangeImage(self):
        """
        La librairie Blueview renvoie les lignes selon un range décroissant
        Cette fonction renvoie l'image avec les index de ligne qui augmentent
        avec la portée
        """
        return self.pixels[::-1,:]

if __name__ == '__main__':
    BlueviewCore.loadBlueviewLibrary('.\\bvtsdk3.dll')

    blwSonReader = BlueviewSonFileReader('mars_20_2013_144049.son')
    print(blwSonReader)
    blwSonReader.setImageFilterFlags(blwSonReader.IMAGE_FILTERFLAG_MEAN9X2)
    blwSonReader.setRangeDataThreshold(200)
    blwSonReader.setTargetStartRange(2.0)

    blwSonWriter = BlueviewSonFileWriter('toto.son',blwSonReader)

    blwNavData = BlueviewNavData()
    blwNavData.setLatitude(48.12345678)
    blwNavData.setLongitude(-4.345678)

    for ping in blwSonReader:
        """
        print ping
        rangeData = ping.getRangeData()
        navData = ping.getNavData()
        if not rangeData.isEmpty():
            rangeData.plot()
        """
        ping.putNavData(blwNavData)
        blwSonWriter.putPing(ping)

