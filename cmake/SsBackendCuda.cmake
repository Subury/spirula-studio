# SS_BACKEND=cuda (default): the CUDA kernels and the engine library.
#
# Defines, for the shared app targets in SsApps.cmake:
#   SS_APP_LIBS     the engine library the apps link
#   SPLAT_CXX_FLAGS     host flags the app targets reuse

enable_language(CUDA)

find_package(CUDAToolkit REQUIRED)

# ---------------------------------------------------------------------------
# Sources
# ---------------------------------------------------------------------------
ss_collect_sources(SPLAT_SOURCES)

# The CUDA half of the backend seam (backend/common/SortScan.h). src/backend/**
# is not listed in cmake/sources.txt on purpose -- the backend targets own it --
# so the CUDA branch adds its own here, exactly as SsBackendVulkan.cmake globs
# backend/vulkan/.
file(GLOB SS_CUDA_BACKEND_SOURCES CONFIGURE_DEPENDS ${SS_SRC}/backend/cuda/*.cu)
list(APPEND SPLAT_SOURCES ${SS_CUDA_BACKEND_SOURCES})
set(SS_IG_DIR ${SS_SRC}/kernels/instantgs)
set(SS_IG_CUDA ${SS_IG_DIR}/InstantRaster.cu
               ${SS_IG_DIR}/InstantOptimizer.cu
               ${SS_IG_DIR}/vendor/rasterizer/forward.cu
               ${SS_IG_DIR}/vendor/rasterizer/backward.cu)

# ---------------------------------------------------------------------------
# Detect CUDA architectures
# ---------------------------------------------------------------------------
if(NOT DEFINED TORCH_CUDA_ARCH_LIST)
    if(NOT TORCH_CUDA_ARCH_LIST)
        # Ask the driver which architectures to build for.
        execute_process(
            COMMAND nvidia-smi --query-gpu=compute_cap --format=csv,noheader
            OUTPUT_VARIABLE SS_SMI_CAPS
            RESULT_VARIABLE SS_SMI_RESULT
            ERROR_QUIET
            OUTPUT_STRIP_TRAILING_WHITESPACE)
        if(SS_SMI_RESULT EQUAL 0)
            string(REPLACE "\r" "" SS_SMI_CAPS "${SS_SMI_CAPS}")
            string(REPLACE "\n" " " TORCH_CUDA_ARCH_LIST "${SS_SMI_CAPS}")
        endif()
    endif()

    if(NOT TORCH_CUDA_ARCH_LIST)
        message(FATAL_ERROR "Could not detect a CUDA GPU. "
            "Pass -DTORCH_CUDA_ARCH_LIST=\"8.6\" (or similar) to set the target architecture.")
    endif()
endif()

# normalize: "8.6" / "8.6 7.5" / "86;75" all become a deduped list like "86;75"
string(REGEX REPLACE "\\." "" TORCH_CUDA_ARCH_LIST "${TORCH_CUDA_ARCH_LIST}")
string(REPLACE " " ";" TORCH_CUDA_ARCH_LIST "${TORCH_CUDA_ARCH_LIST}")
list(REMOVE_DUPLICATES TORCH_CUDA_ARCH_LIST)

message(STATUS "CUDA architecture(s): ${TORCH_CUDA_ARCH_LIST}")

# The training kernels use Ampere MMA and asynchronous copies. Keep older
# CUDA builds usable with the native renderer, including mixed arch lists.
set(SS_IG_SUPPORTED ON)
foreach(arch ${TORCH_CUDA_ARCH_LIST})
    if(arch LESS 80 OR CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 12)
        set(SS_IG_SUPPORTED OFF)
    endif()
endforeach()
if(SS_IG_SUPPORTED)
    list(APPEND SPLAT_SOURCES ${SS_IG_CUDA})
    set_source_files_properties(${SS_IG_CUDA} PROPERTIES
        INCLUDE_DIRECTORIES "${SS_IG_DIR}/vendor")
else()
    message(STATUS "InstantGS raster disabled for this CUDA target list")
    list(APPEND SPLAT_SOURCES ${SS_IG_DIR}/Unavailable.cpp)
endif()

# "<arch>-real" emits cubin only; the bare form also emits PTX. See
# SS_CUDA_EMBED_PTX in SsOptions.cmake for why the default drops it.
set(CMAKE_CUDA_ARCHITECTURES "")
foreach(arch ${TORCH_CUDA_ARCH_LIST})
    if(SS_CUDA_EMBED_PTX)
        list(APPEND CMAKE_CUDA_ARCHITECTURES "${arch}")
    else()
        list(APPEND CMAKE_CUDA_ARCHITECTURES "${arch}-real")
    endif()
endforeach()

# ---------------------------------------------------------------------------
# Compiler flags
#
# The base host flags are backend-neutral and set in SsOptions.cmake; this
# only appends the CUDA-specific parts.
# ---------------------------------------------------------------------------
if(MSVC)
    add_compile_options(
        $<$<COMPILE_LANGUAGE:CXX>:/Zc:preprocessor>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>
    )
endif()

# Detect OpenMP
find_package(OpenMP)
if(OpenMP_CXX_FOUND AND NOT APPLE)
    message(STATUS "Compiling with OpenMP")
    list(APPEND SPLAT_CXX_FLAGS "-DAT_PARALLEL_OPENMP")
else()
    message(STATUS "Compiling without OpenMP...")
endif()

# macOS ARM64 special case
if(APPLE AND CMAKE_SYSTEM_PROCESSOR MATCHES "arm64")
    message(STATUS "Enabling macOS ARM64 flags")
    add_compile_options("-arch" "arm64")
    add_link_options("-arch" "arm64")
endif()

# nvcc flags
set(SPLAT_NVCC_FLAGS
    "-O3" "--use_fast_math"
    "--expt-relaxed-constexpr"
    "-Xcudafe=--diag_suppress=20012"
    "-Xcudafe=--diag_suppress=550"
    "--threads" "0"
    "-Xptxas" "--warn-on-double-precision-use"
)

# cubin/PTX line info (adds embedded source; needed for profiling but bloats
# the fatbin). Off unless SS_DEBUG_SYMBOLS.
if(SS_DEBUG_SYMBOLS)
    list(APPEND SPLAT_NVCC_FLAGS "-lineinfo" "--generate-line-info" "--source-in-ptx")
endif()



# Host side optimizations
if(NOT WIN32)
    # list(APPEND SPLAT_NVCC_FLAGS "-Xcompiler=-O3,-march=native")
    # Host debug symbols (nvcc -Xcompiler=-g). Off unless SS_DEBUG_SYMBOLS.
    if(SS_DEBUG_SYMBOLS)
        list(APPEND SPLAT_NVCC_FLAGS "-Xcompiler=-g")
    endif()
endif()

# ---------------------------------------------------------------------------
# The engine library
# ---------------------------------------------------------------------------
# Static: the engine API has no dllexport annotations (a Linux .so exports
# everything by default), so a static lib sidesteps that on Windows and makes
# `spirula` a self-contained executable.
add_library(csrc STATIC ${SPLAT_SOURCES})

option(SS_IG_PAPER "Build the optional InstantGS training pipeline on Linux" OFF)
if(SS_IG_PAPER)
    if(NOT SS_IG_SUPPORTED OR NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
        message(FATAL_ERROR "SS_IG_PAPER needs Linux, CUDA 12+ and SM 80+")
    endif()
    set(SS_PAPER ${SS_IG_DIR}/paper)
    file(GLOB_RECURSE SS_PAPER_SOURCES CONFIGURE_DEPENDS
        ${SS_PAPER}/ig/*.cu ${SS_PAPER}/ig/*.cpp)
    file(GLOB SS_PAPER_TOP CONFIGURE_DEPENDS ${SS_PAPER}/Paper*.cu)
    add_library(spirula_paper SHARED ${SS_PAPER_SOURCES} ${SS_PAPER_TOP})
    set(SS_PAPER_CCCL "" CACHE PATH "CUDA 12.9 CCCL headers for InstantGS onesweep")
    if(SS_PAPER_CCCL)
        set_source_files_properties(${SS_PAPER}/ig/common/radix_sort.cu
            ${SS_PAPER}/ig/training/densification/densification_select.cu
            PROPERTIES INCLUDE_DIRECTORIES "${SS_PAPER_CCCL}")
    endif()
    target_include_directories(spirula_paper PRIVATE ${SS_PAPER}/ig ${SS_PAPER} ${SS_SRC})
    target_link_libraries(spirula_paper PRIVATE CUDA::cudart ${CMAKE_DL_LIBS})
    set_target_properties(spirula_paper PROPERTIES CXX_STANDARD 20 CUDA_STANDARD 17
        CXX_VISIBILITY_PRESET hidden CUDA_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES)
    target_compile_options(spirula_paper PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
    target_link_options(spirula_paper PRIVATE "-Wl,--no-undefined")
    target_link_libraries(csrc spirula_paper)
    target_sources(csrc PRIVATE ${SS_SRC}/engine/EnginePaper.cu ${SS_SRC}/engine/PanoramaFaces.cpp)
    set_property(SOURCE ${SS_SRC}/app/TrainerCore.cpp APPEND PROPERTY COMPILE_DEFINITIONS SS_IG_PAPER)
endif()

target_include_directories(csrc PRIVATE
    ${SS_SRC}
    ${SS_SRC}/external/apriltag
    ${CMAKE_BINARY_DIR}      # app_generated/viewer_html.h
    ${CUDAToolkit_INCLUDE_DIRS}
)

find_package(Threads REQUIRED)
target_link_libraries(csrc CUDA::cudart Threads::Threads ss_i18n ${CMAKE_DL_LIBS})   # dlopen: NVML
if(OpenMP_CXX_FOUND AND NOT APPLE)
    # OpenMP::OpenMP_CXX's flags are language-guarded, so nvcc never sees them.
    target_link_libraries(csrc OpenMP::OpenMP_CXX)
endif()

target_compile_options(csrc PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${SPLAT_CXX_FLAGS}>
    $<$<COMPILE_LANGUAGE:C>:${SPLAT_C_FLAGS}>
    $<$<COMPILE_LANGUAGE:CUDA>:${SPLAT_NVCC_FLAGS}>
)

set_property(TARGET csrc PROPERTY CXX_STANDARD 17)
set_property(TARGET csrc PROPERTY CUDA_STANDARD 17)

# backend/cuda/KernelProfilerCuda.cu interposes cudaLaunchKernel here. Without
# --wrap its object is never pulled out of the archive and the SS_PROFILE
# per-kernel table is absent; nothing else changes.
include(CheckLinkerFlag)
check_linker_flag(CXX "LINKER:--wrap=cudaLaunchKernel" SS_HAS_LINKER_WRAP)
if(SS_HAS_LINKER_WRAP)
    target_link_options(csrc INTERFACE "LINKER:--wrap=cudaLaunchKernel")
    # Redirect this thread's legacy launches only during a managed graph step.
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA"
       AND CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 13
       AND CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 14)
        set_source_files_properties(${SS_SRC}/backend/cuda/InstantGsGraph.cu
            PROPERTIES COMPILE_DEFINITIONS SS_GRAPH_WRAP=1)
        foreach(api IN ITEMS __cudaLaunchKernel cudaMemset cudaMemsetAsync
                             cudaMemcpy cudaMemcpyAsync cudaFree)
            target_link_options(csrc INTERFACE "LINKER:--wrap=${api}")
        endforeach()
    endif()
endif()

set(SS_APP_LIBS csrc CUDA::cudart)

# ---------------------------------------------------------------------------
# Cross-backend parity tools -- CUDA side (dump reference outputs; the Vulkan
# build's twin executables compare against them). See backend/vulkan/README.md.
# The Vulkan branch builds its comparing twins unconditionally.
# ---------------------------------------------------------------------------
if(SS_BUILD_BACKEND_TESTS)
    if(SS_IG_SUPPORTED)
        add_executable(instantgs_raster ${SS_SRC}/backend/tests/instantgs_raster.cu)
        target_include_directories(instantgs_raster PRIVATE ${SS_SRC})
        target_link_libraries(instantgs_raster PRIVATE csrc CUDA::cudart)
        target_compile_options(instantgs_raster PRIVATE --expt-relaxed-constexpr)
        set_property(TARGET instantgs_raster PROPERTY CUDA_STANDARD 17)

        add_executable(instantgs_adam ${SS_SRC}/backend/tests/instantgs_adam.cu)
        target_include_directories(instantgs_adam PRIVATE ${SS_SRC} ${SS_IG_DIR}/vendor)
        target_link_libraries(instantgs_adam PRIVATE csrc CUDA::cudart)
        target_compile_options(instantgs_adam PRIVATE --expt-relaxed-constexpr)
        set_property(TARGET instantgs_adam PROPERTY CUDA_STANDARD 17)
    endif()
    add_executable(instantgs_relocation_mask
        ${SS_SRC}/backend/tests/instantgs_relocation_mask.cu)
    target_include_directories(instantgs_relocation_mask PRIVATE ${SS_SRC})
    add_executable(instantgs_views ${SS_SRC}/backend/tests/instantgs_views.cu)
    target_include_directories(instantgs_views PRIVATE ${SS_SRC})
    target_compile_options(instantgs_views PRIVATE --expt-relaxed-constexpr)
    set_target_properties(instantgs_views instantgs_relocation_mask PROPERTIES CUDA_STANDARD 17)
    get_source_file_property(SS_GRAPH_DEFINES ${SS_SRC}/backend/cuda/InstantGsGraph.cu COMPILE_DEFINITIONS)
    if(SS_GRAPH_DEFINES)
        add_executable(instantgs_graph ${SS_SRC}/backend/tests/instantgs_graph.cu)
        target_include_directories(instantgs_graph PRIVATE ${SS_SRC})
        target_link_libraries(instantgs_graph PRIVATE csrc CUDA::cudart)
        set_property(TARGET instantgs_graph PROPERTY CUDA_STANDARD 17)
    endif()
    file(GLOB SS_PARITY_TESTS CONFIGURE_DEPENDS
        ${SS_SRC}/backend/tests/*.cpp
        ${SS_SRC}/backend/tests/engine/*.cpp)
    foreach(test_src ${SS_PARITY_TESTS})
        get_filename_component(test_name ${test_src} NAME_WE)
        add_executable(${test_name} ${test_src})
        target_include_directories(${test_name} PRIVATE
            ${SS_SRC}
            ${CUDAToolkit_INCLUDE_DIRS})
        target_link_libraries(${test_name} PRIVATE csrc CUDA::cudart)
        target_compile_options(${test_name} PRIVATE
            $<$<COMPILE_LANGUAGE:CXX>:${SPLAT_CXX_FLAGS}>)
    endforeach()
endif()
