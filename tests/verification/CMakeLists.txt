add_executable(apogee_verification
    astro_core_tests.cpp)
target_compile_features(apogee_verification PRIVATE cxx_std_20)
target_link_libraries(apogee_verification
    PRIVATE apogee_astro_core Catch2::Catch2WithMain)

add_executable(apogee_solver_verification
    solver_tests.cpp)
target_compile_features(apogee_solver_verification PRIVATE cxx_std_20)
target_link_libraries(apogee_solver_verification
    PRIVATE apogee_solvers Catch2::Catch2WithMain)

if(TARGET apogee_workbench_model)
    add_executable(apogee_workbench_mission_verification
        workbench_mission_tests.cpp)
    target_compile_features(apogee_workbench_mission_verification PRIVATE cxx_std_20)
    target_link_libraries(apogee_workbench_mission_verification
        PRIVATE apogee_workbench_model Catch2::Catch2WithMain)
endif()

include(Catch)
catch_discover_tests(apogee_verification)
catch_discover_tests(apogee_solver_verification)
if(TARGET apogee_workbench_mission_verification)
    catch_discover_tests(apogee_workbench_mission_verification)
endif()
