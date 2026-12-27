add_executable(ovwb_tests test_main.cpp)

target_link_libraries(ovwb_tests PRIVATE ovwb_core)
target_compile_definitions(ovwb_tests PRIVATE OVWB_SOURCE_DIR="${CMAKE_SOURCE_DIR}")

if(WIN32)
    target_sources(ovwb_tests PRIVATE
        ${CMAKE_SOURCE_DIR}/apps/win32/hardware.cpp
        ${CMAKE_SOURCE_DIR}/apps/win32/process.cpp
        ${CMAKE_SOURCE_DIR}/apps/win32/text.cpp
        ${CMAKE_SOURCE_DIR}/apps/win32/wic_image.cpp
    )
    target_include_directories(ovwb_tests PRIVATE ${CMAKE_SOURCE_DIR}/apps/win32)
    target_link_libraries(ovwb_tests PRIVATE advapi32 dxgi setupapi shell32 windowscodecs ole32)
endif()

if(MSVC)
    target_compile_options(ovwb_tests PRIVATE /W4 /permissive- /EHsc)
else()
    target_compile_options(ovwb_tests PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_test(NAME ovwb_core_tests COMMAND ovwb_tests)
