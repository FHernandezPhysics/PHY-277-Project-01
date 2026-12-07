message(STATUS "Build tests")

function(add_project_test test_name source_file)
    add_executable(${test_name} ${source_file})
    target_link_libraries(${test_name} PRIVATE Project01)
    add_test(NAME ${test_name} COMMAND ${test_name})
endfunction()

add_project_test(vectorTest vectorTest.cc)
add_project_test(matrixTest matrixTest.cc)
add_project_test(layerTest layerTest.cc)
add_project_test(linearLayerTest linearLayerTest.cc)
add_project_test(lossTest lossTest.cc)
add_project_test(networkTest networkTest.cc)
