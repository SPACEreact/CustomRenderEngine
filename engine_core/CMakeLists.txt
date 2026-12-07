cmake_minimum_required(VERSION 3.20)
project(engine_core LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(ENGINE_WITH_OIDN "Link Intel OpenImageDenoise for --denoise" ON)

find_package(Vulkan REQUIRED)

# glm: system package, else fetch (header-only)
find_package(glm CONFIG QUIET)
if(NOT glm_FOUND)
  include(FetchContent)
  FetchContent_Declare(glm GIT_REPOSITORY https://github.com/g-truc/glm.git GIT_TAG 1.0.1 GIT_SHALLOW TRUE)
  FetchContent_MakeAvailable(glm)
endif()

# ---- geometry-scaling dependencies (FetchContent into the build folder only; nothing installed)
include(FetchContent)
set(FETCHCONTENT_QUIET ON)
# zeux/meshoptimizer (MIT): meshlets, LOD simplification, cluster bounds
FetchContent_Declare(meshoptimizer GIT_REPOSITORY https://github.com/zeux/meshoptimizer.git GIT_TAG v0.22
                     GIT_SHALLOW TRUE)
# spnda/fastgltf (MIT): .glb / .gltf loading (simdjson comes with it)
set(FASTGLTF_COMPILE_AS_CPP20 ON CACHE BOOL "" FORCE)
FetchContent_Declare(fastgltf GIT_REPOSITORY https://github.com/spnda/fastgltf.git GIT_TAG v0.8.0 GIT_SHALLOW TRUE)
# richgel999/bc7enc_rdo (MIT / public domain): BC7 encoder for impostor atlases
FetchContent_Declare(bc7enc_rdo GIT_REPOSITORY https://github.com/richgel999/bc7enc_rdo.git
                     GIT_TAG b9438627eef73a1157e84201b6fa6eb2ffd6d9f0)
# KhronosGroup/KTX-Software (Apache-2.0): KTX2 containers, libktx only
set(KTX_FEATURE_TOOLS OFF CACHE BOOL "" FORCE)
set(KTX_FEATURE_TESTS OFF CACHE BOOL "" FORCE)
set(KTX_FEATURE_GL_UPLOAD OFF CACHE BOOL "" FORCE)
set(KTX_FEATURE_VK_UPLOAD OFF CACHE BOOL "" FORCE)
set(KTX_FEATURE_DOC OFF CACHE BOOL "" FORCE)
set(KTX_FEATURE_JS OFF CACHE BOOL "" FORCE)
set(KTX_FEATURE_LOADTEST_APPS OFF CACHE BOOL "" FORCE)
set(KTX_FEATURE_STATIC_LIBRARY ON CACHE BOOL "" FORCE)
FetchContent_Declare(ktx GIT_REPOSITORY https://github.com/KhronosGroup/KTX-Software.git GIT_TAG v4.3.2)
# jrouwe/JoltPhysics (MIT): rigid-body debris (splinters, planks) with buoyancy and hull collisions
set(DOUBLE_PRECISION OFF CACHE BOOL "" FORCE)
set(GENERATE_DEBUG_SYMBOLS OFF CACHE BOOL "" FORCE)
set(CROSS_PLATFORM_DETERMINISTIC OFF CACHE BOOL "" FORCE)
set(INTERPROCEDURAL_OPTIMIZATION OFF CACHE BOOL "" FORCE)
set(OBJECT_LAYER_BITS 16 CACHE STRING "" FORCE)
set(USE_AVX512 OFF CACHE BOOL "" FORCE)
set(ENABLE_ALL_WARNINGS OFF CACHE BOOL "" FORCE)
set(CPP_RTTI_ENABLED ON CACHE BOOL "" FORCE)
set(CPP_EXCEPTIONS_ENABLED ON CACHE BOOL "" FORCE)
FetchContent_Declare(JoltPhysics GIT_REPOSITORY https://github.com/jrouwe/JoltPhysics.git GIT_TAG v5.2.0 GIT_SHALLOW TRUE
                     SOURCE_SUBDIR Build)
FetchContent_MakeAvailable(meshoptimizer fastgltf ktx JoltPhysics)
FetchContent_GetProperties(bc7enc_rdo)
if(NOT bc7enc_rdo_POPULATED)
  FetchContent_Populate(bc7enc_rdo)
endif()

# bc7enc_rdo ships no CMake target: build the pieces we use as one static library
add_library(third_party_codecs STATIC
  ${bc7enc_rdo_SOURCE_DIR}/bc7enc.cpp ${bc7enc_rdo_SOURCE_DIR}/bc7decomp.cpp ${bc7enc_rdo_SOURCE_DIR}/rgbcx.cpp)
target_include_directories(third_party_codecs PUBLIC ${bc7enc_rdo_SOURCE_DIR})
set_target_properties(third_party_codecs PROPERTIES POSITION_INDEPENDENT_CODE ON)
if(NOT MSVC)
  target_compile_options(third_party_codecs PRIVATE -O2 -w)
endif()

add_executable(engine_core
  src/main.cpp src/vk_core.cpp src/scene.cpp src/renderer.cpp src/stb_impl.cpp
  src/ImpostorBaker.cpp src/ImpostorRenderer.cpp src/MeshletManager.cpp src/GltfLoader.cpp src/Ktx2Texture.cpp
  src/VramTracker.cpp src/AssetTools.cpp src/Ibl.cpp src/SmokeParticles.cpp src/DebrisPhysics.cpp)
target_include_directories(engine_core PRIVATE src third_party/stb third_party)
# Vulkan clip space is z in [0, 1]: must be set for every translation unit before glm is first included
target_compile_definitions(engine_core PRIVATE GLM_FORCE_DEPTH_ZERO_TO_ONE)
target_link_libraries(engine_core PRIVATE Vulkan::Vulkan glm::glm meshoptimizer fastgltf::fastgltf ktx ktx_read third_party_codecs Jolt)
if(MSVC)
  target_compile_options(engine_core PRIVATE /W3 /O2)
  target_compile_definitions(engine_core PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
else()
  target_compile_options(engine_core PRIVATE -Wall -Wno-missing-field-initializers -O2)
  find_package(Threads REQUIRED)
  target_link_libraries(engine_core PRIVATE Threads::Threads)
endif()

if(ENGINE_WITH_OIDN)
  find_package(OpenImageDenoise 2 CONFIG QUIET)
  if(OpenImageDenoise_FOUND)
    target_link_libraries(engine_core PRIVATE OpenImageDenoise)
    target_compile_definitions(engine_core PRIVATE ENGINE_WITH_OIDN)
    message(STATUS "OpenImageDenoise found: --denoise enabled")
  else()
    message(STATUS "OpenImageDenoise not found: building without denoiser")
  endif()
endif()

# ---- GLSL -> SPIR-V (glslc from the Vulkan SDK / shaderc, or glslangValidator)
find_program(GLSLC glslc HINTS $ENV{VULKAN_SDK}/bin $ENV{VULKAN_SDK}/Bin)
find_program(GLSLANG glslangValidator HINTS $ENV{VULKAN_SDK}/bin $ENV{VULKAN_SDK}/Bin)
file(GLOB SHADER_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/shaders/*.vert ${CMAKE_CURRENT_SOURCE_DIR}/shaders/*.frag
     ${CMAKE_CURRENT_SOURCE_DIR}/shaders/*.comp)
file(GLOB SHADER_INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}/shaders/*.glsl)
set(SHADER_OUT ${CMAKE_CURRENT_BINARY_DIR}/shaders)
file(MAKE_DIRECTORY ${SHADER_OUT})
set(SPV_FILES)
foreach(src ${SHADER_SOURCES})
  get_filename_component(name ${src} NAME)
  set(spv ${SHADER_OUT}/${name}.spv)
  if(GLSLC)
    set(cmd ${GLSLC} --target-env=vulkan1.3 -O -I ${CMAKE_CURRENT_SOURCE_DIR}/shaders ${src} -o ${spv})
  elseif(GLSLANG)
    set(cmd ${GLSLANG} -V --target-env vulkan1.3 -I${CMAKE_CURRENT_SOURCE_DIR}/shaders ${src} -o ${spv})
  else()
    message(FATAL_ERROR "glslc or glslangValidator is required (install the Vulkan SDK)")
  endif()
  add_custom_command(OUTPUT ${spv} COMMAND ${cmd}
    DEPENDS ${src} ${SHADER_INCLUDES} COMMENT "GLSL ${name}")
  list(APPEND SPV_FILES ${spv})
endforeach()
add_custom_target(shaders ALL DEPENDS ${SPV_FILES})
add_dependencies(engine_core shaders)
