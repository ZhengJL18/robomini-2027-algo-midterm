cmake_minimum_required(VERSION 3.16)
project(RoboMiniLights LANGUAGES CXX)

find_package(OpenCV REQUIRED COMPONENTS core imgcodecs imgproc)

add_executable(single_target single_target.cpp)
target_compile_features(single_target PRIVATE cxx_std_17)
target_include_directories(single_target PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(single_target PRIVATE ${OpenCV_LIBS})
