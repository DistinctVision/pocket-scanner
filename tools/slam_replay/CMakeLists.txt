cmake_minimum_required(VERSION 3.22)
project(pocket_slam_replay LANGUAGES CXX)

find_package(stella_vslam 0.7.0 EXACT CONFIG REQUIRED)
find_package(OpenCV 4 REQUIRED COMPONENTS core imgproc calib3d)

set(TRACKER_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../android/app/src/main/cpp")
add_library(pocket_slam_replay SHARED
    replay_bridge.cpp
    "${TRACKER_DIR}/slam_tracker.cpp"
    "${TRACKER_DIR}/neural_pose.cpp")
target_compile_features(pocket_slam_replay PRIVATE cxx_std_17)
target_include_directories(pocket_slam_replay PRIVATE "${TRACKER_DIR}")
target_link_libraries(pocket_slam_replay PRIVATE stella_vslam::stella_vslam
    opencv_core opencv_imgproc opencv_calib3d)
