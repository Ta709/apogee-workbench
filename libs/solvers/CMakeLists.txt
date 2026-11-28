add_library(mycopernicus_solvers
    src/lambert.cpp
    src/porkchop.cpp
    src/differential_corrector.cpp
    src/shooting.cpp)

add_library(mycopernicus::solvers ALIAS mycopernicus_solvers)

target_include_directories(mycopernicus_solvers
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(mycopernicus_solvers PUBLIC cxx_std_20)
target_link_libraries(mycopernicus_solvers
    PUBLIC
        mycopernicus_astro_core
        Eigen3::Eigen)
