if(NOT DEFINED MYCOPERNICUS_GLFW_TARGET)
    message(FATAL_ERROR "The workbench requires MYCOPERNICUS_GLFW_TARGET to name an existing GLFW target")
endif()
if(NOT TARGET "${MYCOPERNICUS_GLFW_TARGET}")
    message(FATAL_ERROR "MYCOPERNICUS_GLFW_TARGET='${MYCOPERNICUS_GLFW_TARGET}' is not an existing target")
endif()

foreach(required_target IN ITEMS
        mycopernicus_astro_core
        mycopernicus_solvers
        mycopernicus_imgui
        mycopernicus_implot
        mycopernicus_glad
        nlohmann_json::nlohmann_json)
    if(NOT TARGET ${required_target})
        message(FATAL_ERROR "The workbench requires target '${required_target}'")
    endif()
endforeach()

add_library(mycopernicus_workbench_model STATIC
    src/mission.cpp)
target_include_directories(mycopernicus_workbench_model PUBLIC include)
target_compile_features(mycopernicus_workbench_model PUBLIC cxx_std_20)
target_link_libraries(mycopernicus_workbench_model
    PUBLIC mycopernicus_astro_core nlohmann_json::nlohmann_json)

add_executable(mycopernicus_workbench
    src/main.cpp)
set_target_properties(mycopernicus_workbench PROPERTIES OUTPUT_NAME workbench)
target_include_directories(mycopernicus_workbench PRIVATE include)
target_compile_features(mycopernicus_workbench PRIVATE cxx_std_20)
target_compile_definitions(mycopernicus_workbench PRIVATE GLFW_INCLUDE_NONE)
target_link_libraries(mycopernicus_workbench PRIVATE
    mycopernicus_workbench_model
    mycopernicus_astro_core
    mycopernicus_solvers
    mycopernicus_imgui
    mycopernicus_implot
    mycopernicus_glad
    ${MYCOPERNICUS_GLFW_TARGET}
    nlohmann_json::nlohmann_json)

if(WIN32)
    target_link_libraries(mycopernicus_workbench PRIVATE opengl32)
endif()
