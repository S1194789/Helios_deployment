std_msgs/Header header

uint16[] data            # 원본 픽셀 데이터 (1D, 16bit)
float32[] theta       # 각 빔의 각도 정보 (theta)
float32 range_tot        # stop_range
float32 offset           # start_range (데드존)
int32 nbrange            # 거리 샘플 수 (height)
int32 nbvoies           # 빔 개수 (width)
float32 theta_ouv        # 화각 (opening angle)
float32 dx               # 가공된 해상도 파라미터
float32 dy