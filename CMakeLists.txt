cmake_minimum_required(VERSION 3.31)
project(PHY277project01 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

enable_testing()

add_subdirectory(libProject01)

add_executable(mainXor mainXor.cpp)
target_link_libraries(mainXor PRIVATE Project01)

add_test(NAME mainXor COMMAND mainXor)

add_subdirectory(tests)
