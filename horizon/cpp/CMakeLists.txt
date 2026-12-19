cmake_minimum_required(VERSION 3.16)
# A wrapper as the project C++ compiler would send every host source/link to
# nvcc, even when Kokkos is disabled. CUDA gets its own compiler below.
set(horizon_cxx_compiler "${CMAKE_CXX_COMPILER}")
if(NOT horizon_cxx_compiler)
    set(horizon_cxx_compiler "$ENV{CXX}")
endif()
if(horizon_cxx_compiler MATCHES "nvcc_wrapper|(^|/)nvcc$")
    message(FATAL_ERROR "Use a host CMAKE_CXX_COMPILER (g++/clang++), not nvcc_wrapper/nvcc. Configure a fresh build or clear the old compiler cache; select nvcc with CMAKE_CUDA_COMPILER and its host compiler with CMAKE_CUDA_HOST_COMPILER.")
endif()
project(horizon LANGUAGES CXX)
include(CTest)

# options
option(HORIZON_PROFILING "enable profiling features" OFF)
option(HORIZON_PROFILING_DETAIL
    "also time every CasADi function call (call_*, csc_to_matrix_*); adds overhead" OFF)
option(HORIZON_BUILD_PYTHON "Build Python bindings" ON)
option(HORIZON_BUILD_EXAMPLES "Build standalone solver examples" ON)
option(HORIZON_TEST_PINOCCHIO "Build optional native Pinocchio integration tests" OFF)
option(HORIZON_TEST_SPOT "Build native Spot contact tests and profiling benchmark" OFF)
option(HORIZON_WITH_PINOCCHIO "Build native Pinocchio kinematics and collision adapters" OFF)
option(HORIZON_WITH_QP "Fetch and build the OSQP, ProxQP and DAQP backends for the iLQR initial-state QP (needs network at configure time)" OFF)
option(HORIZON_WITH_HPIPM "Fetch and build BLASFEO and HPIPM, the structured OCP-QP step solver of the iLQR (needs network at configure time)" OFF)
option(HORIZON_WITH_OPENVDB "Build OpenVDB distance-field support and mesh converter" OFF)
option(HORIZON_WITH_KOKKOS "Build Kokkos collision batches across shooting nodes" OFF)
option(HORIZON_BENCH_KOKKOS_KERNELS "Build optional collision accumulation library comparison" OFF)
option(HORIZON_TEST_KYON_COLLISION "Build integration test against the Kyon URDF" OFF)
# On by default: the dense iLQR backward pass (and the header-only Pinocchio
# algorithms compiled into Horizon) run 1.7-3x faster with AVX2/FMA than with
# the SSE2 baseline. Turn it off for CPUs without AVX2.
option(HORIZON_ENABLE_AVX2
    "Compile host code with AVX2/FMA; the binaries require a CPU with AVX2" ON)

if(HORIZON_ENABLE_AVX2)
    if(EXISTS /proc/cpuinfo AND NOT CMAKE_CROSSCOMPILING)
        file(STRINGS /proc/cpuinfo horizon_cpu_flags REGEX "^flags" LIMIT_COUNT 1)
        if(NOT horizon_cpu_flags MATCHES " avx2( |$)" OR NOT horizon_cpu_flags MATCHES " fma( |$)")
            message(WARNING "HORIZON_ENABLE_AVX2 is ON but this CPU lacks AVX2/FMA: "
                "the binaries will not run here. Configure with -DHORIZON_ENABLE_AVX2=OFF "
                "unless you are building for another machine.")
        endif()
    endif()
    # CUDA host code too: Eigen code shared between host and CUDA objects
    # (inline functions, Eigen::Ref temporaries) must agree, or the linker
    # mixes AVX and SSE instantiations of the same inline function.
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-mavx2>
                        $<$<COMPILE_LANGUAGE:CXX>:-mfma>
                        "$<$<COMPILE_LANGUAGE:CUDA>:SHELL:-Xcompiler -mavx2,-mfma>")
    # AVX raises Eigen's default alignment to 32 bytes, which changes the
    # layout of Eigen members shared with libraries built without it
    # (Pinocchio, casadi_kin_dyn). Keep the SSE alignment: same ABI, AVX code.
    add_compile_definitions(EIGEN_MAX_ALIGN_BYTES=16)
    # With FMA available GCC fuses a*b + c wherever its code generation
    # allows, so an unrelated edit can change rounding (and the path of
    # sensitive solves). Keep our arithmetic as written: Eigen's vector
    # kernels still use FMA through intrinsics, at no measurable cost.
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>
                        "$<$<COMPILE_LANGUAGE:CUDA>:SHELL:-Xcompiler -ffp-contract=off>")
endif()

if(${HORIZON_PROFILING})
    add_definitions(-DHORIZON_PROFILING)
    if(${HORIZON_PROFILING_DETAIL})
        add_definitions(-DHORIZON_PROFILING_DETAIL)
    endif()
endif()

find_package(Eigen3 REQUIRED)
find_package(casadi 3.5.5 REQUIRED)
find_package(yaml-cpp REQUIRED)
find_package(tinyxml2 REQUIRED)

set(CMAKE_POSITION_INDEPENDENT_CODE TRUE)
set(CMAKE_CXX_STANDARD 20)

# ilqr library
add_library(horizon STATIC
    src/functions.cpp
    src/variables.cpp
    src/bounds.cpp)

target_link_libraries(horizon Eigen3::Eigen casadi::casadi)
target_include_directories(horizon PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
                                         $<INSTALL_INTERFACE:include>)

add_library(ilqr STATIC
    src/ilqr.cpp
    src/ilqr_options.cpp
    src/reference.cpp
    src/ilqr_kkt_solver.cpp
    src/ilqr_forward_pass.cpp
    src/ilqr_backward_pass.cpp
    src/wrapped_function.cpp
    src/profiling.cpp
    src/codegen_function.cpp
    src/iterate_filter.cpp
    src/ilqr_function.cpp
    src/ilqr_casadi_function.cpp
    src/ilqr_compatibility_diagnostics.cpp
    src/ilqr_state_space_workspace.cpp
    src/ilqr_state_space.cpp
    src/ilqr_managed.cpp
    src/ilqr_symbolic_geometry.cpp
    src/ilqr_symbolic.cpp
    src/collision.cpp
    src/collision_clearance.cpp
    src/collision_model_io.cpp
    src/ilqr_qp_solver.cpp
    src/ilqr_qp_osqp.cpp
    src/ilqr_qp_daqp.cpp
    src/ilqr_qp_proxqp.cpp
    src/ilqr_ocp_qp_hpipm.cpp
    src/ilqr_ocp_qp_step.cpp
)

if(HORIZON_WITH_QP)
    include(cmake/HorizonQp.cmake)
    target_link_libraries(ilqr horizon_qp)
endif()

if(HORIZON_WITH_HPIPM)
    include(cmake/HorizonHpipm.cmake)
    target_link_libraries(ilqr horizon_hpipm)
endif()

if(HORIZON_WITH_PINOCCHIO)
    find_package(pinocchio REQUIRED)
    target_sources(ilqr PRIVATE src/pinocchio_kinematics.cpp src/pinocchio_robot.cpp src/pinocchio_robot_dynamics.cpp src/pinocchio_contact.cpp src/pinocchio_collision.cpp src/pinocchio_sphere_clearance.cpp)
    target_link_libraries(ilqr pinocchio::pinocchio)
    target_compile_definitions(ilqr PUBLIC HORIZON_WITH_PINOCCHIO=1)
endif()

if(HORIZON_WITH_OPENVDB)
    find_package(OpenVDB REQUIRED)
    target_sources(ilqr PRIVATE src/openvdb_collision.cpp)
    target_link_libraries(ilqr OpenVDB::openvdb)
    target_compile_definitions(ilqr PUBLIC HORIZON_WITH_OPENVDB=1)
    add_executable(horizon_mesh_to_sdf src/mesh_to_sdf.cpp)
    target_link_libraries(horizon_mesh_to_sdf PRIVATE OpenVDB::openvdb)
    install(TARGETS horizon_mesh_to_sdf RUNTIME DESTINATION bin)
endif()

if(HORIZON_WITH_KOKKOS)
    # Suppress Kokkos's global C++ compiler/link launcher, including for CUDA
    # installations built in the traditional nvcc_wrapper mode.
    set(Kokkos_LAUNCH_COMPILER OFF)
    find_package(Kokkos 4 REQUIRED COMPONENTS separable_compilation)
    include(cmake/HorizonKokkos.cmake)
    # Only these portable Kokkos sources instantiate device kernels (runtime
    # initialization shares the collision device unit behind an opaque API).
    # They form a separate library, so ilqr stays host-only: Kokkos is a
    # PRIVATE dependency and its include directories, compile definitions and
    # CUDA flags never reach consumers. Public headers are Kokkos-free; only
    # the link line (static archives, CUDA runtime) propagates, and only to
    # targets that link horizon_kokkos.
    add_library(horizon_kokkos STATIC src/kokkos_collision.cpp src/device_collision.cpp)
    horizon_kokkos_device_sources(src/kokkos_collision.cpp src/device_collision.cpp)
    target_link_libraries(horizon_kokkos PUBLIC ilqr PRIVATE Kokkos::kokkos)
    target_compile_definitions(horizon_kokkos PUBLIC HORIZON_WITH_KOKKOS=1)
    if(Kokkos_ENABLE_CUDA)
        if(CMAKE_VERSION VERSION_LESS 3.18)
            message(FATAL_ERROR "CUDA builds require CMake 3.18 or newer for CUDA C++20 support")
        endif()
        if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
            set(CMAKE_CUDA_ARCHITECTURES ${Kokkos_CUDA_ARCHITECTURES})
        endif()
        enable_language(CUDA)
        set(CMAKE_CUDA_STANDARD 20)
        set(CMAKE_CUDA_STANDARD_REQUIRED ON)
        if(NOT DEFINED CMAKE_CUDA_RUNTIME_LIBRARY)
            set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)
        endif()
        horizon_kokkos_native_cuda_options(Kokkos::kokkoscore Kokkos::kokkoscontainers
            Kokkos::kokkosalgorithms Kokkos::kokkossimd Kokkos::kokkos)
        set_target_properties(horizon_kokkos PROPERTIES LINKER_LANGUAGE CXX CUDA_STANDARD 20
            CUDA_STANDARD_REQUIRED ON CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")
        if(Kokkos_ENABLE_CUDA_RELOCATABLE_DEVICE_CODE)
            # Resolve device symbols inside the archive: consumers link with
            # the host compiler and need no device-link step of their own.
            set_target_properties(horizon_kokkos PROPERTIES CUDA_SEPARABLE_COMPILATION ON
                CUDA_RESOLVE_DEVICE_SYMBOLS ON)
        endif()
    endif()
    install(TARGETS horizon_kokkos DESTINATION lib)
endif()

# sqp library
add_library(sqp STATIC
    src/wrapped_function.cpp
    src/profiling.cpp
    src/sqp.cpp
)


target_link_libraries(ilqr Eigen3::Eigen casadi::casadi pthread tinyxml2::tinyxml2 yaml-cpp)
target_include_directories(ilqr PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
                                      $<INSTALL_INTERFACE:include>)
target_link_libraries(sqp Eigen3::Eigen casadi::casadi ilqr)

install(TARGETS horizon ilqr sqp
    DESTINATION lib)
install(DIRECTORY include/ DESTINATION include)


# python binding
if(HORIZON_BUILD_PYTHON)
set(PYBIND11_PYTHON_VERSION 3)
find_package(pybind11 REQUIRED)

pybind11_add_module(pyilqr src/pyilqr.cpp src/pyilqr_functions.cpp src/pyilqr_collision.cpp src/pyilqr_reference.cpp)
if(HORIZON_WITH_PINOCCHIO)
    target_sources(pyilqr PRIVATE src/pyilqr_pinocchio.cpp)
endif()
target_link_libraries(pyilqr PUBLIC ilqr)
if(HORIZON_WITH_KOKKOS)
    target_link_libraries(pyilqr PUBLIC horizon_kokkos)
endif()

if(BUILD_TESTING)
    if(PYTHON_EXECUTABLE)
        set(horizon_test_python "${PYTHON_EXECUTABLE}")
    elseif(Python_EXECUTABLE)
        set(horizon_test_python "${Python_EXECUTABLE}")
    else()
        find_package(Python3 REQUIRED COMPONENTS Interpreter)
        set(horizon_test_python "${Python3_EXECUTABLE}")
    endif()
    add_test(NAME pythonIlqrInterop COMMAND ${CMAKE_COMMAND} -E env
        "HORIZON_PYILQR_EXTENSION=$<TARGET_FILE:pyilqr>"
        "OMP_NUM_THREADS=1" "OPENBLAS_NUM_THREADS=1" "MPLBACKEND=Agg"
        "${horizon_test_python}" -m unittest horizon.tests.test_ilqr_python_interop horizon.tests.test_ilqr_initial_state_qp horizon.tests.test_ocp_qp_hpipm horizon.tests.test_ilqr_hpipm_step horizon.tests.test_device_collision_rows horizon.tests.test_reaching_dataset horizon.tests.test_native_model horizon.tests.test_native_frame_kinematics horizon.tests.test_native_robot horizon.tests.test_native_problem horizon.tests.test_collision_helpers horizon.tests.test_user_api horizon.tests.test_reference -v)
    set_tests_properties(pythonIlqrInterop PROPERTIES
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../.." LABELS "python;ilqr" TIMEOUT 300)
endif()

pybind11_add_module(pysqp src/pysqp.cpp)
target_link_libraries(pysqp PUBLIC sqp Eigen3::Eigen casadi::casadi)

add_custom_command(TARGET pyilqr POST_BUILD
    COMMAND cp $<TARGET_FILE:pyilqr> ../solvers
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    COMMENT "Copying $<TARGET_FILE:pyilqr> to pkg dir"
)

add_custom_command(TARGET pysqp POST_BUILD
    COMMAND cp $<TARGET_FILE:pysqp> ../solvers
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    COMMENT "Copying $<TARGET_FILE:pysqp> to pkg dir"
)

IF(NOT DEFINED ENV{CONDA_DEFAULT_ENV})
    add_custom_target(generate_python_package
        COMMAND ./copy_external_dependencies.py $<TARGET_FILE:pyilqr> -c -d horizon/external_libs --solib-dst horizon/solvers --solib-rpath ../external_libs
        COMMAND ./copy_external_dependencies.py $<TARGET_FILE:pysqp> -c -d horizon/external_libs --solib-dst horizon/solvers --solib-rpath ../external_libs
        COMMAND ./copy_external_dependencies.py libcasadi_conic_osqp.so -c -f -d horizon/external_libs
        DEPENDS pysqp pyilqr
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}/../..
        COMMENT "Generating package ${MODULE_NAME}"
        )
ELSE()
    add_custom_target(generate_python_package
        COMMAND ./copy_external_dependencies.py $<TARGET_FILE:pyilqr> -c -d horizon/external_libs --solib-dst horizon/solvers --solib-rpath ../external_libs
        COMMAND ./copy_external_dependencies.py $<TARGET_FILE:pysqp> -c -d horizon/external_libs --solib-dst horizon/solvers --solib-rpath ../external_libs
        DEPENDS pysqp pyilqr
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}/../..
        COMMENT "Generating package ${MODULE_NAME}"
    )
ENDIF()

add_custom_target(upload_python_package
    COMMAND twine upload dist/*
    DEPENDS generate_python_package
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}/../..
    COMMENT "Uploading package ${MODULE_NAME}"
    )

# test executable
endif()
if(HORIZON_BUILD_EXAMPLES)
configure_file(examples/example_paths.h.in ${CMAKE_CURRENT_BINARY_DIR}/example_paths.h @ONLY)
if(BUILD_TESTING AND HORIZON_BUILD_PYTHON)
    execute_process(COMMAND "${horizon_test_python}" -c "import viser, yourdfpy, trimesh, matplotlib"
                    RESULT_VARIABLE horizon_visual_dependencies OUTPUT_QUIET ERROR_QUIET)
    function(horizon_add_visual_test lesson)
        if(horizon_visual_dependencies EQUAL 0)
            add_test(NAME python_native_${lesson}_visualize COMMAND ${CMAKE_COMMAND} -E env
                "HORIZON_PYILQR_EXTENSION=$<TARGET_FILE:pyilqr>"
                "OMP_NUM_THREADS=1" "OPENBLAS_NUM_THREADS=1" "MPLBACKEND=Agg"
                "${horizon_test_python}" -m horizon.tests.run_native_example
                horizon.examples.native.${lesson} --visualize --visualization-seconds 0.2
                --viewer-port 0 --quiet)
            set_tests_properties(python_native_${lesson}_visualize PROPERTIES
                WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../.."
                LABELS "python;examples;visualization" TIMEOUT 300 RUN_SERIAL TRUE)
        endif()
    endfunction()
endif()
foreach(lesson IN ITEMS 01_symbolic 02_parameters)
add_executable(native_${lesson} examples/${lesson}.cpp)
target_link_libraries(native_${lesson} PRIVATE ilqr)
target_include_directories(native_${lesson} PRIVATE ${CMAKE_CURRENT_BINARY_DIR})
if(BUILD_TESTING)
    add_test(NAME native_${lesson} COMMAND native_${lesson})
    if(HORIZON_BUILD_PYTHON)
        add_test(NAME python_native_${lesson} COMMAND ${CMAKE_COMMAND} -E env
            "HORIZON_PYILQR_EXTENSION=$<TARGET_FILE:pyilqr>"
            "OMP_NUM_THREADS=1" "OPENBLAS_NUM_THREADS=1"
            "${horizon_test_python}" -m horizon.tests.run_native_example horizon.examples.native.${lesson})
        set_tests_properties(python_native_${lesson} PROPERTIES
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../.." TIMEOUT 120)
        horizon_add_visual_test(${lesson})
    endif()
endif()
endforeach()
if(BUILD_TESTING)
    add_test(NAME native_cli_options COMMAND native_01_symbolic
        --nodes 20 --threads 1 --max-iterations 30 --dt 0.1)
    if(HORIZON_BUILD_PYTHON)
        add_test(NAME python_native_cli_options COMMAND ${CMAKE_COMMAND} -E env
            "HORIZON_PYILQR_EXTENSION=$<TARGET_FILE:pyilqr>"
            "OMP_NUM_THREADS=1" "OPENBLAS_NUM_THREADS=1"
            "${horizon_test_python}" -m horizon.tests.run_native_example horizon.examples.native.01_symbolic
            --nodes 20 --threads 1 --max-iterations 30 --dt 0.1)
        set_tests_properties(python_native_cli_options PROPERTIES
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../.." TIMEOUT 120)
    endif()
endif()
if(HORIZON_WITH_PINOCCHIO)
    foreach(lesson IN ITEMS 03_robot_kinematics 04_self_collision 05_environment_primitive 07_whole_body_ik 08_whole_body_self_collision 09_contact_forward 10_contact_inverse)
    add_executable(native_${lesson} examples/${lesson}.cpp)
    target_link_libraries(native_${lesson} PRIVATE ilqr pinocchio::pinocchio)
    target_include_directories(native_${lesson} PRIVATE ${CMAKE_CURRENT_BINARY_DIR})
    if(BUILD_TESTING)
        add_test(NAME native_${lesson} COMMAND native_${lesson})
        if(HORIZON_BUILD_PYTHON)
            add_test(NAME python_native_${lesson} COMMAND ${CMAKE_COMMAND} -E env
                "HORIZON_PYILQR_EXTENSION=$<TARGET_FILE:pyilqr>"
                "OMP_NUM_THREADS=1" "OPENBLAS_NUM_THREADS=1"
                "${horizon_test_python}" -m horizon.tests.run_native_example horizon.examples.native.${lesson})
            set_tests_properties(python_native_${lesson} PROPERTIES
                WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../.." TIMEOUT 120)
            horizon_add_visual_test(${lesson})
        endif()
    endif()
    endforeach()
    if(BUILD_TESTING)
        set_tests_properties(native_08_whole_body_self_collision PROPERTIES RUN_SERIAL TRUE TIMEOUT 300)
        if(HORIZON_BUILD_PYTHON)
            set_tests_properties(python_native_08_whole_body_self_collision PROPERTIES RUN_SERIAL TRUE TIMEOUT 300)
        endif()
    endif()
    if(HORIZON_WITH_KOKKOS)
        add_executable(native_11_accelerated_collision examples/11_accelerated_collision.cpp)
        target_link_libraries(native_11_accelerated_collision PRIVATE horizon_kokkos pinocchio::pinocchio)
        target_include_directories(native_11_accelerated_collision PRIVATE ${CMAKE_CURRENT_BINARY_DIR})
        if(BUILD_TESTING)
            add_test(NAME native_11_accelerated_collision COMMAND native_11_accelerated_collision)
            set_tests_properties(native_11_accelerated_collision PROPERTIES TIMEOUT 300 RUN_SERIAL TRUE
                ENVIRONMENT "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
            if(HORIZON_BUILD_PYTHON)
                add_test(NAME python_native_11_accelerated_collision COMMAND ${CMAKE_COMMAND} -E env
                    "HORIZON_PYILQR_EXTENSION=$<TARGET_FILE:pyilqr>"
                    "OMP_NUM_THREADS=1" "OPENBLAS_NUM_THREADS=1"
                    "${horizon_test_python}" -m horizon.tests.run_native_example horizon.examples.native.11_accelerated_collision)
                set_tests_properties(python_native_11_accelerated_collision PROPERTIES
                    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../.." TIMEOUT 300 RUN_SERIAL TRUE)
                horizon_add_visual_test(11_accelerated_collision)
                add_test(NAME python_native_12_realtime_iteration COMMAND ${CMAKE_COMMAND} -E env
                    "HORIZON_PYILQR_EXTENSION=$<TARGET_FILE:pyilqr>"
                    "OMP_NUM_THREADS=1" "OPENBLAS_NUM_THREADS=1"
                    "${horizon_test_python}" -m horizon.tests.run_native_example horizon.examples.native.12_realtime_iteration)
                set_tests_properties(python_native_12_realtime_iteration PROPERTIES
                    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../.." TIMEOUT 300 RUN_SERIAL TRUE)
                horizon_add_visual_test(12_realtime_iteration)
                add_test(NAME python_native_13_realtime_dynamics COMMAND ${CMAKE_COMMAND} -E env
                    "HORIZON_PYILQR_EXTENSION=$<TARGET_FILE:pyilqr>"
                    "OMP_NUM_THREADS=1" "OPENBLAS_NUM_THREADS=1"
                    "${horizon_test_python}" -m horizon.tests.run_native_example horizon.examples.native.13_realtime_dynamics)
                set_tests_properties(python_native_13_realtime_dynamics PROPERTIES
                    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../.." TIMEOUT 300 RUN_SERIAL TRUE)
                horizon_add_visual_test(13_realtime_dynamics)
            endif()
        endif()
    endif()
    if(HORIZON_WITH_OPENVDB)
        add_executable(native_06_environment_mesh examples/06_environment_mesh.cpp)
        target_link_libraries(native_06_environment_mesh PRIVATE ilqr pinocchio::pinocchio)
        target_include_directories(native_06_environment_mesh PRIVATE ${CMAKE_CURRENT_BINARY_DIR})
        if(BUILD_TESTING)
            set(example_mesh_sdf "${CMAKE_CURRENT_BINARY_DIR}/example_obstacle.vdb")
            add_test(NAME native_mesh_sdf_setup COMMAND horizon_mesh_to_sdf
                "${CMAKE_CURRENT_SOURCE_DIR}/examples/data/obstacle.stl" "${example_mesh_sdf}" 0.025 16)
            set_tests_properties(native_mesh_sdf_setup PROPERTIES FIXTURES_SETUP native_mesh_sdf)
            add_test(NAME native_06_environment_mesh COMMAND native_06_environment_mesh)
            add_test(NAME native_06_mesh_override COMMAND native_06_environment_mesh --sdf "${example_mesh_sdf}")
            set_tests_properties(native_06_mesh_override PROPERTIES FIXTURES_REQUIRED native_mesh_sdf)
            if(HORIZON_BUILD_PYTHON)
                add_test(NAME python_native_06_environment_mesh COMMAND ${CMAKE_COMMAND} -E env
                    "HORIZON_PYILQR_EXTENSION=$<TARGET_FILE:pyilqr>"
                    "OMP_NUM_THREADS=1" "OPENBLAS_NUM_THREADS=1"
                    "${horizon_test_python}" -m horizon.tests.run_native_example horizon.examples.native.06_environment_mesh)
                set_tests_properties(python_native_06_environment_mesh PROPERTIES
                    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../.." TIMEOUT 120)
                horizon_add_visual_test(06_environment_mesh)
            endif()
        endif()
    endif()
    add_executable(kyon_collision_example src/kyon_collision_example.cpp)
    target_link_libraries(kyon_collision_example PRIVATE ilqr pinocchio::pinocchio)
    if(HORIZON_WITH_KOKKOS)
        target_link_libraries(kyon_collision_example PRIVATE horizon_kokkos)
    endif()
    install(TARGETS kyon_collision_example RUNTIME DESTINATION bin)
endif()
add_executable(ilqr_mixed_example src/ilqr_mixed_example.cpp)
target_link_libraries(ilqr_mixed_example ilqr)
if(BUILD_TESTING)
    add_test(NAME ilqr_mixed_example COMMAND ilqr_mixed_example)
endif()
add_executable(ilqr_test src/ilqr_test.cpp)
target_link_libraries(ilqr_test ilqr)

add_executable(sqp_test src/sqp_test.cpp)
target_link_libraries(sqp_test sqp)

add_executable(sqp_test2 src/sqp_test2.cpp)
target_link_libraries(sqp_test2 sqp)
endif()


if(BUILD_TESTING)
    add_subdirectory(tests)
endif()
