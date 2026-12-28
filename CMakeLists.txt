cmake_minimum_required(VERSION 3.21)

project(OpenVINOWorkbench VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(OVWB_BUILD_TESTS "Build the portable core tests" ON)
option(OVWB_WITH_OPENVINO "Build the Windows OpenVINO application" ${WIN32})

add_library(ovwb_core STATIC
    core/src/benchmark.cpp
    core/src/dependency_catalog.cpp
    core/src/device_matrix.cpp
    core/src/download.cpp
    core/src/image.cpp
    core/src/json.cpp
    core/src/model_catalog.cpp
    core/src/npu_strategy.cpp
    core/src/postprocessing.cpp
    core/src/preprocessing.cpp
    core/src/results.cpp
    core/src/sha256.cpp
    core/src/tuner.cpp
)

target_include_directories(ovwb_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/core/include)

if(MSVC)
    target_compile_options(ovwb_core PRIVATE /W4 /permissive- /EHsc)
else()
    target_compile_options(ovwb_core PRIVATE -Wall -Wextra -Wpedantic)
endif()

if(OVWB_WITH_OPENVINO AND NOT WIN32)
    message(FATAL_ERROR "OVWB_WITH_OPENVINO is only available on Windows")
endif()

if(WIN32 AND OVWB_WITH_OPENVINO)
    find_package(OpenVINO REQUIRED COMPONENTS Runtime)

    add_executable(OpenVINOWorkbench
        apps/win32/app.cpp
        apps/win32/external_tools.cpp
        apps/win32/file_dialog.cpp
        apps/win32/hardware.cpp
        apps/win32/main.cpp
        apps/win32/openvino_engine.cpp
        apps/win32/power.cpp
        apps/win32/process.cpp
        apps/win32/runtime.cpp
        apps/win32/security.cpp
        apps/win32/text.cpp
        apps/win32/wic_image.cpp
        apps/win32/winhttp_downloader.cpp
    )

    target_include_directories(OpenVINOWorkbench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/apps/win32)
    target_link_libraries(OpenVINOWorkbench PRIVATE
        ovwb_core
        openvino::runtime
        powrprof
        winhttp
        wintrust
        crypt32
        advapi32
        dxgi
        setupapi
        uuid
        windowscodecs
        comdlg32
        ole32
        shell32
    )

    if(MSVC)
        target_compile_options(OpenVINOWorkbench PRIVATE /W4 /permissive- /EHsc)
        target_link_options(OpenVINOWorkbench PRIVATE
            "$<$<CONFIG:Debug>:/DELAYLOAD:openvinod.dll>"
            "$<$<NOT:$<CONFIG:Debug>>:/DELAYLOAD:openvino.dll>"
        )
        target_link_libraries(OpenVINOWorkbench PRIVATE delayimp)
    endif()

    add_custom_command(TARGET OpenVINOWorkbench POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_directory
            ${CMAKE_CURRENT_SOURCE_DIR}/config $<TARGET_FILE_DIR:OpenVINOWorkbench>/config
        COMMAND ${CMAKE_COMMAND} -E copy_directory
            ${CMAKE_CURRENT_SOURCE_DIR}/assets $<TARGET_FILE_DIR:OpenVINOWorkbench>/assets
    )

    install(TARGETS OpenVINOWorkbench RUNTIME DESTINATION .)
    install(DIRECTORY config assets DESTINATION .)
endif()

include(CTest)
if(BUILD_TESTING AND OVWB_BUILD_TESTS)
    add_subdirectory(tests)
endif()
