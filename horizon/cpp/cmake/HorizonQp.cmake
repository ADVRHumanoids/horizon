# Optional QP backends for the iLQR initial-state step (HORIZON_WITH_QP).
#
# Three open-source solvers of different families, fetched at pinned tags and
# built from source as static libraries (no system installation involved):
#   OSQP     ADMM, operator splitting              Apache-2.0
#   ProxQP   proximal augmented Lagrangian (proxsuite, dense backend)   BSD-2
#   DAQP     dual active set, dense, hot-startable  MIT
# Each defines HORIZON_WITH_<NAME>=1 on the `horizon_qp` interface target.
include(FetchContent)
set(FETCHCONTENT_QUIET ON)
set(BUILD_SHARED_LIBS_SAVED ${BUILD_SHARED_LIBS})
set(BUILD_SHARED_LIBS OFF)

add_library(horizon_qp INTERFACE)

# Build a dependency in-tree but outside `all` and `install`: the solvers are
# linked statically into ilqr and must not add their own install rules.
macro(horizon_qp_fetch name)
    FetchContent_GetProperties(${name})
    if(NOT ${name}_POPULATED)
        FetchContent_Populate(${name})
        set(horizon_skip_install ${CMAKE_SKIP_INSTALL_RULES})
        set(CMAKE_SKIP_INSTALL_RULES ON)
        add_subdirectory(${${name}_SOURCE_DIR} ${${name}_BINARY_DIR} EXCLUDE_FROM_ALL)
        set(CMAKE_SKIP_INSTALL_RULES ${horizon_skip_install})
    endif()
endmacro()

# --- OSQP -------------------------------------------------------------------
FetchContent_Declare(osqp_src GIT_REPOSITORY https://github.com/osqp/osqp.git GIT_TAG v1.0.0 GIT_SHALLOW ON)
set(OSQP_BUILD_UNITTESTS OFF CACHE BOOL "" FORCE)
set(OSQP_BUILD_DEMO_EXE OFF CACHE BOOL "" FORCE)
set(OSQP_ALGEBRA_BACKEND "builtin" CACHE STRING "" FORCE)
set(OSQP_ENABLE_PRINTING ON CACHE BOOL "" FORCE)
horizon_qp_fetch(osqp_src)
target_link_libraries(horizon_qp INTERFACE osqpstatic)
target_compile_definitions(horizon_qp INTERFACE HORIZON_WITH_OSQP=1)

# --- DAQP -------------------------------------------------------------------
FetchContent_Declare(daqp_src GIT_REPOSITORY https://github.com/darnstrom/daqp.git GIT_TAG v0.7.2 GIT_SHALLOW ON)
horizon_qp_fetch(daqp_src)
target_link_libraries(horizon_qp INTERFACE daqpstat)
target_include_directories(horizon_qp INTERFACE ${daqp_src_SOURCE_DIR}/include)
target_compile_definitions(horizon_qp INTERFACE HORIZON_WITH_DAQP=1)

# --- ProxQP (proxsuite) -------------------------------------------------------
FetchContent_Declare(proxsuite_src GIT_REPOSITORY https://github.com/Simple-Robotics/proxsuite.git
                     GIT_TAG v0.7.2 GIT_SHALLOW ON GIT_SUBMODULES ""
                     # Its jrl-cmakemodules need cmake_minimum_required >= 3.22 at the top level.
                     PATCH_COMMAND sed -i "s/cmake_minimum_required(VERSION 3.10)/cmake_minimum_required(VERSION 3.22)/" CMakeLists.txt)
set(BUILD_TESTING_SAVED ${BUILD_TESTING})
set(BUILD_TESTING OFF)
set(BUILD_PYTHON_INTERFACE OFF CACHE BOOL "" FORCE)
set(BUILD_WITH_VECTORIZATION_SUPPORT OFF CACHE BOOL "" FORCE)
set(BUILD_WITH_OPENMP_SUPPORT OFF CACHE BOOL "" FORCE)
set(INSTALL_DOCUMENTATION OFF CACHE BOOL "" FORCE)
set(BUILD_DOCUMENTATION OFF CACHE BOOL "" FORCE)
horizon_qp_fetch(proxsuite_src)
target_link_libraries(horizon_qp INTERFACE proxsuite)
target_compile_definitions(horizon_qp INTERFACE HORIZON_WITH_PROXQP=1)
set(BUILD_TESTING ${BUILD_TESTING_SAVED})
set(BUILD_SHARED_LIBS ${BUILD_SHARED_LIBS_SAVED})
