if(NOT DEFINED APOGEE_GLFW_TARGET)
    message(FATAL_ERROR "The workbench requires APOGEE_GLFW_TARGET to name an existing GLFW target")
endif()
if(NOT TARGET "${APOGEE_GLFW_TARGET}")
    message(FATAL_ERROR "APOGEE_GLFW_TARGET='${APOGEE_GLFW_TARGET}' is not an existing target")
endif()

foreach(required_target IN ITEMS
        apogee_astro_core
        apogee_solvers
        apogee_imgui
        apogee_implot
        apogee_glad
        nlohmann_json::nlohmann_json)
    if(NOT TARGET ${required_target})
        message(FATAL_ERROR "The workbench requires target '${required_target}'")
    endif()
endforeach()

add_library(apogee_workbench_model STATIC
    src/mission.cpp)
target_include_directories(apogee_workbench_model PUBLIC include)
target_compile_features(apogee_workbench_model PUBLIC cxx_std_20)
target_link_libraries(apogee_workbench_model
    PUBLIC apogee_astro_core nlohmann_json::nlohmann_json)

add_executable(apogee_workbench
    src/main.cpp)
set_target_properties(apogee_workbench PROPERTIES OUTPUT_NAME workbench)
target_include_directories(apogee_workbench PRIVATE include)
target_compile_features(apogee_workbench PRIVATE cxx_std_20)
target_compile_definitions(apogee_workbench PRIVATE GLFW_INCLUDE_NONE)
target_link_libraries(apogee_workbench PRIVATE
    apogee_workbench_model
    apogee_astro_core
    apogee_solvers
    apogee_imgui
    apogee_implot
    apogee_glad
    ${APOGEE_GLFW_TARGET}
    nlohmann_json::nlohmann_json)

if(WIN32)
    target_link_libraries(apogee_workbench PRIVATE opengl32)
endif()
