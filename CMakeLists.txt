cmake_minimum_required(VERSION 3.25)
project(MyCopernicus VERSION 0.1.0 LANGUAGES C CXX)

option(MYCOPERNICUS_BUILD_WORKBENCH "Build the native OpenGL/ImGui application" ON)
option(MYCOPERNICUS_BUILD_TESTS "Build backend verification tests" ON)
option(MYCOPERNICUS_WARNINGS_AS_ERRORS "Treat project warnings as errors" OFF)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include(FetchContent)
set(FETCHCONTENT_UPDATES_DISCONNECTED ON CACHE BOOL "Do not update already-populated FetchContent dependencies" FORCE)

# Resolve local packages first; FetchContent is the reproducible fallback.
find_package(Eigen3 3.4 QUIET CONFIG NO_CMAKE_PACKAGE_REGISTRY)
if(NOT TARGET Eigen3::Eigen)
    FetchContent_Declare(eigen3
        GIT_REPOSITORY https://gitlab.com/libeigen/eigen.git
        GIT_TAG 3.4.0
        GIT_SHALLOW TRUE)
    # Eigen uses BUILD_TESTING; keep its large upstream test tree out of this build.
    set(BUILD_TESTING OFF)
    FetchContent_MakeAvailable(eigen3)
    unset(BUILD_TESTING)
endif()

find_package(nlohmann_json 3.11 QUIET CONFIG NO_CMAKE_PACKAGE_REGISTRY)
if(NOT TARGET nlohmann_json::nlohmann_json)
    FetchContent_Declare(nlohmann_json
        GIT_REPOSITORY https://github.com/nlohmann/json.git
        GIT_TAG v3.12.0
        GIT_SHALLOW TRUE)
    set(JSON_BuildTests OFF CACHE BOOL "Disable nlohmann/json upstream tests" FORCE)
    FetchContent_MakeAvailable(nlohmann_json)
endif()

find_package(glfw3 QUIET CONFIG NO_CMAKE_PACKAGE_REGISTRY)
if(TARGET glfw)
    set(MYCOPERNICUS_GLFW_TARGET glfw)
elseif(TARGET glfw3::glfw)
    set(MYCOPERNICUS_GLFW_TARGET glfw3::glfw)
else()
    FetchContent_Declare(glfw
        GIT_REPOSITORY https://github.com/glfw/glfw.git
        GIT_TAG 3.4
        GIT_SHALLOW TRUE)
    set(GLFW_BUILD_DOCS OFF CACHE BOOL "Disable GLFW docs" FORCE)
    set(GLFW_BUILD_TESTS OFF CACHE BOOL "Disable GLFW tests" FORCE)
    set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "Disable GLFW examples" FORCE)
    FetchContent_MakeAvailable(glfw)
    set(MYCOPERNICUS_GLFW_TARGET glfw)
endif()

FetchContent_Declare(glad
    GIT_REPOSITORY https://github.com/Dav1dde/glad.git
    GIT_TAG v2.0.8
    GIT_SHALLOW TRUE)
FetchContent_MakeAvailable(glad)
# GLAD v2 keeps its CMake entry point under cmake/ rather than the repository root.
add_subdirectory(${glad_SOURCE_DIR}/cmake ${glad_BINARY_DIR}/cmake)
glad_add_library(mycopernicus_glad REPRODUCIBLE API gl:core=4.5)

if(MYCOPERNICUS_BUILD_WORKBENCH)
    find_package(OpenGL REQUIRED)

    # Pin the upstream docking branch snapshot used for the native dockspace UI.
    FetchContent_Declare(imgui
        GIT_REPOSITORY https://github.com/ocornut/imgui.git
        GIT_TAG 144727fad6ded3055d388dadc4072c9c25ee1891
        GIT_SHALLOW FALSE)
    FetchContent_MakeAvailable(imgui)

    add_library(mycopernicus_imgui STATIC
        ${imgui_SOURCE_DIR}/imgui.cpp
        ${imgui_SOURCE_DIR}/imgui_draw.cpp
        ${imgui_SOURCE_DIR}/imgui_tables.cpp
        ${imgui_SOURCE_DIR}/imgui_widgets.cpp
        ${imgui_SOURCE_DIR}/backends/imgui_impl_glfw.cpp
        ${imgui_SOURCE_DIR}/backends/imgui_impl_opengl3.cpp)
    target_include_directories(mycopernicus_imgui PUBLIC
        ${imgui_SOURCE_DIR}
        ${imgui_SOURCE_DIR}/backends)
    target_link_libraries(mycopernicus_imgui PUBLIC ${MYCOPERNICUS_GLFW_TARGET} OpenGL::GL)

    FetchContent_Declare(implot
        GIT_REPOSITORY https://github.com/epezent/implot.git
        GIT_TAG v1.1
        GIT_SHALLOW TRUE)
    FetchContent_MakeAvailable(implot)
    add_library(mycopernicus_implot STATIC
        ${implot_SOURCE_DIR}/implot.cpp
        ${implot_SOURCE_DIR}/implot_items.cpp)
    target_include_directories(mycopernicus_implot PUBLIC ${implot_SOURCE_DIR})
    target_link_libraries(mycopernicus_implot PUBLIC mycopernicus_imgui)
endif()

# Apply strict warnings to first-party code only; upstream dependency sources keep
# their own warning policy so a clean project build is not buried in vendored noise.
if(MSVC)
    add_compile_options(/W4 /permissive- /Zc:__cplusplus)
    if(MYCOPERNICUS_WARNINGS_AS_ERRORS)
        add_compile_options(/WX)
    endif()
else()
    add_compile_options(-Wall -Wextra -Wpedantic -Wconversion -Wshadow)
    if(MYCOPERNICUS_WARNINGS_AS_ERRORS)
        add_compile_options(-Werror)
    endif()
endif()

find_package(Threads REQUIRED)

add_subdirectory(libs/astro_core)
add_subdirectory(libs/solvers)
target_link_libraries(mycopernicus_astro_core PUBLIC Threads::Threads)
target_link_libraries(mycopernicus_solvers PUBLIC Threads::Threads)

if(MYCOPERNICUS_BUILD_WORKBENCH)
    add_subdirectory(apps/workbench)
endif()

if(MYCOPERNICUS_BUILD_TESTS)
    set(BUILD_TESTING ON)
    include(CTest)
    FetchContent_Declare(Catch2
        GIT_REPOSITORY https://github.com/catchorg/Catch2.git
        GIT_TAG v3.16.1
        GIT_SHALLOW TRUE)
    set(CATCH_BUILD_TESTING OFF CACHE BOOL "Disable Catch2's own tests" FORCE)
    set(CATCH_INSTALL_DOCS OFF CACHE BOOL "Disable Catch2 docs" FORCE)
    set(CATCH_INSTALL_EXTRAS OFF CACHE BOOL "Disable Catch2 extras" FORCE)
    FetchContent_MakeAvailable(Catch2)
    add_subdirectory(tests/verification)
endif()
