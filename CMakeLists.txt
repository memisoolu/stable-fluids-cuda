cmake_minimum_required(VERSION 3.16)
project(fluid_sim LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_compile_options(-Wall -Wextra)

add_executable(fluid_sim src/main.cpp src/Solver.cpp src/Output.cpp)

enable_testing()
add_executable(test_grid tests/test_grid.cpp)
add_test(NAME grid COMMAND test_grid)
add_executable(test_advection tests/test_advection.cpp src/Solver.cpp)
add_test(NAME advection COMMAND test_advection)
add_executable(test_project tests/test_project.cpp src/Solver.cpp)
add_test(NAME project COMMAND test_project)
add_executable(test_velocity tests/test_velocity.cpp src/Solver.cpp)
add_test(NAME velocity COMMAND test_velocity)
add_executable(test_obstacle tests/test_obstacle.cpp src/Solver.cpp)
add_test(NAME obstacle COMMAND test_obstacle)
add_executable(test_diffuse tests/test_diffuse.cpp src/Solver.cpp)
add_test(NAME diffuse COMMAND test_diffuse)
add_executable(test_taylor_green tests/test_taylor_green.cpp src/Solver.cpp)
add_test(NAME taylor_green COMMAND test_taylor_green)
