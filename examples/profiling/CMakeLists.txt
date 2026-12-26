cmake_minimum_required(VERSION 3.13)
project(profiling LANGUAGES CXX)

find_package(Celerity 0.7.1 REQUIRED)

add_executable(profiling profiling.cc)
add_celerity_to_target(TARGET profiling SOURCES profiling.cc)
