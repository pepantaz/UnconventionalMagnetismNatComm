cmake_minimum_required(VERSION 3.16)
project(UnconventionalFiguresCpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Python (+ NumPy headers) is needed by matplotlib-cpp (Fig. 2 and Fig. 3).
find_package(Python3 REQUIRED COMPONENTS Interpreter Development NumPy)
find_package(Eigen3 REQUIRED NO_MODULE)
find_package(OpenCV REQUIRED)
find_package(Boost REQUIRED CONFIG)   # header-only: boost/math Bessel functions

add_executable(
    unconventional_figures
    src/main.cpp
    src/unconventional_figures.cpp
    src/multilayer_greens_function.cpp
)

target_include_directories(unconventional_figures PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(unconventional_figures PRIVATE
    Python3::Python
    Python3::NumPy
    Eigen3::Eigen
    Boost::boost
    ${OpenCV_LIBS}
)

if(MSVC)
    target_compile_options(unconventional_figures PRIVATE /W4)
else()
    target_compile_options(unconventional_figures PRIVATE -O2 -Wall -Wextra -Wpedantic)
endif()
