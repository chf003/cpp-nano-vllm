# --- Metal Kernel Sources ---
file(GLOB_RECURSE METAL_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/*.metal"
)

# --- Compile Discovered Metal Sources ---
set(METAL_AIR_FILES)
foreach(SOURCE IN LISTS METAL_SOURCES)
    file(RELATIVE_PATH RELATIVE_SOURCE
        "${CMAKE_CURRENT_SOURCE_DIR}" "${SOURCE}"
    )

    set(AIR_FILE "${CMAKE_CURRENT_BINARY_DIR}/${RELATIVE_SOURCE}.air")
    get_filename_component(AIR_DIRECTORY "${AIR_FILE}" DIRECTORY)

    add_custom_command(
        OUTPUT "${AIR_FILE}"
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${AIR_DIRECTORY}"
        COMMAND xcrun -sdk macosx metal
                -c "${SOURCE}" -o "${AIR_FILE}"
        DEPENDS "${SOURCE}"
        VERBATIM
    )

    list(APPEND METAL_AIR_FILES "${AIR_FILE}")
endforeach()

# --- Link Compiled Metal AIR Files into a Metallib ---
set(METALLIB_PATH "${CMAKE_CURRENT_BINARY_DIR}/kernels.metallib")

# Track changes to the source list, including removed files.
set(SOURCE_MANIFEST "${CMAKE_CURRENT_BINARY_DIR}/kernel_sources.txt")
file(GENERATE
    OUTPUT "${SOURCE_MANIFEST}"
    CONTENT "${METAL_SOURCES}\n"
)

add_custom_command(
    OUTPUT "${METALLIB_PATH}"
    COMMAND xcrun -sdk macosx metallib
            ${METAL_AIR_FILES} -o "${METALLIB_PATH}"
    DEPENDS ${METAL_AIR_FILES} "${SOURCE_MANIFEST}"
    VERBATIM
)

add_custom_target(metal_kernels DEPENDS "${METALLIB_PATH}")

# Make this variable available in the parent directory.
set(METALLIB_PATH "${METALLIB_PATH}" PARENT_SCOPE)



# host side helpers
file(GLOB_RECURSE METAL_HOST_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/ops/*.cpp"
)
add_library(metal_kernel_ops STATIC ${METAL_HOST_SOURCES})
target_compile_features(metal_kernel_ops PUBLIC cxx_std_20)

target_include_directories(metal_kernel_ops PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/headers" "${PROJECT_SOURCE_DIR}/include"
)
