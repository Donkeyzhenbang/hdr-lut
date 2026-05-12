cmake_minimum_required(VERSION 3.14)
project(enhance_alg VERSION 1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenCV REQUIRED)

add_executable(enhance_alg
    main.cpp
    enhance.cpp
    evaluate.cpp
)

target_include_directories(enhance_alg PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(enhance_alg ${OpenCV_LIBS})
