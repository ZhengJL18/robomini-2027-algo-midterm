cmake_minimum_required(VERSION 3.16)
project(RoboMiniCamera LANGUAGES CXX)

find_package(OpenCV REQUIRED COMPONENTS core highgui videoio)

add_executable(robomini_camera main.cpp)
target_compile_features(robomini_camera PRIVATE cxx_std_17)
target_include_directories(robomini_camera PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(robomini_camera PRIVATE ${OpenCV_LIBS})
