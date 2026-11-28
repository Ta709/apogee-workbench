add_library(mycopernicus_astro_core
    src/constants.cpp
    src/frames.cpp
    src/ephemeris.cpp
    src/dynamics.cpp
    src/integrator.cpp
    src/mission.cpp)

add_library(mycopernicus::astro_core ALIAS mycopernicus_astro_core)
target_include_directories(mycopernicus_astro_core
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>)
target_compile_features(mycopernicus_astro_core PUBLIC cxx_std_20)
target_link_libraries(mycopernicus_astro_core
    PUBLIC Eigen3::Eigen nlohmann_json::nlohmann_json)
