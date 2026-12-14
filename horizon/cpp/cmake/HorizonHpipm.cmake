# Optional HPIPM backend for the iLQR step (HORIZON_WITH_HPIPM): a structured
# interior-point solver of OCP QPs (stage-wise dynamics, costs, box and
# general constraints, soft-constraint slacks), on BLASFEO linear algebra.
# Both are fetched at pinned tags (BSD-2) and built from source as static
# libraries, outside `all` and `install`; defines HORIZON_WITH_HPIPM=1 on the
# `horizon_hpipm` interface target.
include(FetchContent)
set(FETCHCONTENT_QUIET ON)
set(BUILD_SHARED_LIBS_SAVED ${BUILD_SHARED_LIBS})
set(BUILD_SHARED_LIBS OFF)

add_library(horizon_hpipm INTERFACE)

macro(horizon_hpipm_fetch name)
    FetchContent_GetProperties(${name})
    if(NOT ${name}_POPULATED)
        FetchContent_Populate(${name})
        set(horizon_skip_install ${CMAKE_SKIP_INSTALL_RULES})
        set(CMAKE_SKIP_INSTALL_RULES ON)
        add_subdirectory(${${name}_SOURCE_DIR} ${${name}_BINARY_DIR} EXCLUDE_FROM_ALL)
        set(CMAKE_SKIP_INSTALL_RULES ${horizon_skip_install})
    endif()
endmacro()

# Both projects read a cache variable TARGET with different values: a normal
# variable set before each add_subdirectory takes precedence in its scope.
FetchContent_Declare(blasfeo_src GIT_REPOSITORY https://github.com/giaf/blasfeo.git
                     GIT_TAG 0.1.4.3 GIT_SHALLOW ON)
if(HORIZON_ENABLE_AVX2)
    set(TARGET X64_INTEL_HASWELL)   # AVX2 + FMA kernels
else()
    set(TARGET GENERIC)
endif()
set(LA HIGH_PERFORMANCE CACHE STRING "" FORCE)
set(MF PANELMAJ CACHE STRING "" FORCE)
set(BLASFEO_EXAMPLES OFF CACHE BOOL "" FORCE)
set(BLASFEO_TESTING OFF CACHE BOOL "" FORCE)
set(BLASFEO_BENCHMARKS OFF CACHE BOOL "" FORCE)
horizon_hpipm_fetch(blasfeo_src)

FetchContent_Declare(hpipm_src GIT_REPOSITORY https://github.com/giaf/hpipm.git
                     GIT_TAG 0.1.4 GIT_SHALLOW ON)
if(HORIZON_ENABLE_AVX2)
    set(TARGET AVX)
else()
    set(TARGET GENERIC)
endif()
set(HPIPM_TESTING OFF CACHE BOOL "" FORCE)
set(BLASFEO_INCLUDE_DIR ${blasfeo_src_SOURCE_DIR}/include)
horizon_hpipm_fetch(hpipm_src)
unset(TARGET)

# The libraries are linked into the Python module (shared): position independent.
set_target_properties(blasfeo hpipm PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_link_libraries(horizon_hpipm INTERFACE hpipm blasfeo)
target_compile_definitions(horizon_hpipm INTERFACE HORIZON_WITH_HPIPM=1)
set(BUILD_SHARED_LIBS ${BUILD_SHARED_LIBS_SAVED})
