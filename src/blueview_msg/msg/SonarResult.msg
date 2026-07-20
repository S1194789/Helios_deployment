std_msgs/Header header

sensor_msgs/Image mosaic
sensor_msgs/Image detection

int32 iping
float32 ddmin
int32 flag_ok
float32 sonar_pixel_x
float32 sonar_pixel_y

float32[] cc2            # 탐지 포인트 [x, y, x, y, ...]
float32[] bb2            # 바운딩 박스 [x, y, w, h, ...]
float32[] tracked        # 추적된 포인트
float32[] x_cable_img    # 예상 케이블 경로 X
float32[] y_cable_img    # 예상 케이블 경로 Y
float64 lat_cable
float64 lon_cable

float64 x_fls            # 가공된 UTM X
float64 y_fls            # 가공된 UTM Y
float64 yaw_fls          # 가공된 헤딩
float32[] contours_flat  # Flat contours [num_points, x1, y1, x2, y2, ...]


