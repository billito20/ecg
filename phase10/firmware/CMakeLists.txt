cmake_minimum_required(VERSION 3.16)
project(ecg_frontend C)

add_library(ecg_frontend SHARED ecg_frontend.c)
set(ecg_targets ecg_frontend)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/ecg_cnn_weights.h")
    add_library(ecg_model SHARED ecg_model.c)
    list(APPEND ecg_targets ecg_model)
endif()
foreach(target IN LISTS ecg_targets)
    set_target_properties(${target} PROPERTIES
        C_STANDARD 99
        C_STANDARD_REQUIRED ON
        WINDOWS_EXPORT_ALL_SYMBOLS ON
    )
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4)
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic)
        target_link_libraries(${target} PRIVATE m)
    endif()
endforeach()
