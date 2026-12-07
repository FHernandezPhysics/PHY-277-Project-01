cmake_minimum_required(VERSION 3.31)
message(STATUS "Build libProject01")

add_library(Project01
    helloWorld.cpp
    Vector.cpp
    Matrix.cpp
    ReLU.cpp
    Sigmoid.cpp
    HyperbolicTangent.cpp
    LinearLayer.cpp
    LossFunction.cpp
    NeuralNetwork.cpp
)

target_include_directories(Project01
    PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}
)

target_compile_options(Project01 PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall;-Wextra;-Wpedantic>
)
