add_library(apogee_solvers
    src/lambert.cpp
    src/porkchop.cpp
    src/differential_corrector.cpp
    src/shooting.cpp)

add_library(apogee::solvers ALIAS apogee_solvers)

target_include_directories(apogee_solvers
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(apogee_solvers PUBLIC cxx_std_20)
target_link_libraries(apogee_solvers
    PUBLIC
        apogee_astro_core
        Eigen3::Eigen)
