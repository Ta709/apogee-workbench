add_executable(mycopernicus_verification
    astro_core_tests.cpp)
target_compile_features(mycopernicus_verification PRIVATE cxx_std_20)
target_link_libraries(mycopernicus_verification
    PRIVATE mycopernicus_astro_core Catch2::Catch2WithMain)

add_executable(mycopernicus_solver_verification
    solver_tests.cpp)
target_compile_features(mycopernicus_solver_verification PRIVATE cxx_std_20)
target_link_libraries(mycopernicus_solver_verification
    PRIVATE mycopernicus_solvers Catch2::Catch2WithMain)

if(TARGET mycopernicus_workbench_model)
    add_executable(mycopernicus_workbench_mission_verification
        workbench_mission_tests.cpp)
    target_compile_features(mycopernicus_workbench_mission_verification PRIVATE cxx_std_20)
    target_link_libraries(mycopernicus_workbench_mission_verification
        PRIVATE mycopernicus_workbench_model Catch2::Catch2WithMain)
endif()

include(Catch)
catch_discover_tests(mycopernicus_verification)
catch_discover_tests(mycopernicus_solver_verification)
if(TARGET mycopernicus_workbench_mission_verification)
    catch_discover_tests(mycopernicus_workbench_mission_verification)
endif()
