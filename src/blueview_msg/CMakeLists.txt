cmake_minimum_required(VERSION 3.8)
project(blueview_msg)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# find dependencies
find_package(ament_cmake REQUIRED)
find_package(builtin_interfaces REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)

set(msg_files
    "msg/SonarInfo.msg"
    "msg/SonarResult.msg"
    "msg/GnssInfo.msg"
)

set(srv_files
    "srv/SetFrequency.srv"
    "srv/SetRange.srv"
)

rosidl_generate_interfaces(${PROJECT_NAME}
    ${msg_files}
    ${srv_files}
    DEPENDENCIES sensor_msgs std_msgs
)

ament_package()
