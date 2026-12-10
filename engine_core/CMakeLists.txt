cmake_minimum_required(VERSION 3.20)
project(engine_core LANGUAGES C CXX)
if(POLICY CMP0169)
  cmake_policy(SET CMP0169 OLD)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(ENGINE_WITH_OIDN "Link Intel OpenImageDenoise for --denoise" ON)

# Auto-hint local Windows Vulkan SDK if VULKAN_SDK is not already set in the environment
set(_VK_SDK_HINTS)
if(DEFINED ENV{VULKAN_SDK})
  list(APPEND _VK_SDK_HINTS "$ENV{VULKAN_SDK}")
endif()
if(WIN32)
  file(GLOB _WIN_VK_SDKS LIST_DIRECTORIES true "C:/VulkanSDK/*")
  if(_WIN_VK_SDKS)
    list(SORT _WIN_VK_SDKS ORDER DESCENDING)
    list(APPEND _VK_SDK_HINTS ${_WIN_VK_SDKS})
    if(NOT DEFINED ENV{VULKAN_SDK} AND NOT DEFINED Vulkan_ROOT)
      list(GET _WIN_VK_SDKS 0 Vulkan_ROOT)
    endif()
  endif()
endif()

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
# Avoid re-fetching / git network checks on incremental reconfigures when _deps is already populated
if(EXISTS "${CMAKE_BINARY_DIR}/_deps/ktx-src/CMakeLists.txt" AND EXISTS "${CMAKE_BINARY_DIR}/_deps/joltphysics-src/Build/CMakeLists.txt")
  set(FETCHCONTENT_UPDATES_DISCONNECTED ON CACHE BOOL "" FORCE)
endif()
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
# Match CMake's default /MD dynamic runtime on MSVC (Jolt defaults to /MT -> LNK2038)
set(USE_STATIC_MSVC_RUNTIME_LIBRARY OFF CACHE BOOL "" FORCE)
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
if(MSVC)
  target_compile_options(third_party_codecs PRIVATE /O2 /w)
else()
  target_compile_options(third_party_codecs PRIVATE -O2 -w)
endif()

add_executable(engine_core
  src/main.cpp src/vk_core.cpp src/GpuCapabilities.cpp src/scene.cpp src/renderer.cpp src/stb_impl.cpp src/FrameWriter.cpp
  src/ImpostorBaker.cpp src/ImpostorRenderer.cpp src/MeshletManager.cpp src/GltfLoader.cpp src/Ktx2Texture.cpp
  src/VramTracker.cpp src/AssetTools.cpp src/Ibl.cpp src/SmokeParticles.cpp src/DebrisPhysics.cpp
  src/FractureTools.cpp src/DestructionRenderer.cpp src/OidnLoader.cpp
  src/GrassRenderer.cpp src/FoliageParticles.cpp src/VertexCacheLoader.cpp
  src/FroxelFog.cpp src/RadianceCascades.cpp src/VolumetricClouds.cpp src/GaussianSplatRenderer.cpp
  src/Character25DRenderer.cpp src/PyChar2DRenderer.cpp)
target_include_directories(engine_core PRIVATE src third_party/stb third_party)
# Vulkan clip space is z in [0, 1]: must be set for every translation unit before glm is first included
target_compile_definitions(engine_core PRIVATE GLM_FORCE_DEPTH_ZERO_TO_ONE)
target_link_libraries(engine_core PRIVATE Vulkan::Vulkan glm::glm meshoptimizer fastgltf::fastgltf ktx ktx_read third_party_codecs Jolt)
if(MSVC)
  target_compile_options(engine_core PRIVATE /W3 /O2 /MP)
  target_compile_definitions(engine_core PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
else()
  target_compile_options(engine_core PRIVATE -Wall -Wno-missing-field-initializers -O2)
  find_package(Threads REQUIRED)
  target_link_libraries(engine_core PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
endif()

if(ENGINE_WITH_OIDN)
  # Dynamic runtime loader (src/OidnLoader.cpp) auto-discovers OpenImageDenoise.dll (Blender 5.x/4.x or OIDN_DLL)
  target_compile_definitions(engine_core PRIVATE ENGINE_WITH_OIDN)
  message(STATUS "OpenImageDenoise dynamic runtime loader enabled (--denoise)")
endif()

# ---- GLSL -> SPIR-V (glslc from the Vulkan SDK / shaderc, or glslangValidator)
set(_GLSL_HINTS)
foreach(_h ${_VK_SDK_HINTS})
  list(APPEND _GLSL_HINTS "${_h}/bin" "${_h}/Bin")
endforeach()
if(UNIX)
  list(APPEND _GLSL_HINTS "/usr/bin" "/usr/local/bin")
endif()
find_program(GLSLC glslc HINTS ${_GLSL_HINTS})
find_program(GLSLANG glslangValidator HINTS ${_GLSL_HINTS})
file(GLOB SHADER_SOURCES CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/shaders/*.vert
     ${CMAKE_CURRENT_SOURCE_DIR}/shaders/*.frag ${CMAKE_CURRENT_SOURCE_DIR}/shaders/*.comp)
file(GLOB SHADER_INCLUDES CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/shaders/*.glsl)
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
