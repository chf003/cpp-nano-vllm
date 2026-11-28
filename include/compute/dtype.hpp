#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string_view>
#include <utility>

using u8 = uint8_t;
using u32 = uint32_t;
using u64 = uint64_t;
using i32 = int32_t;
using f32 = float;

namespace compute {

enum class DType {
    Float32,
    Int32,
    Uint8,
    Uint64,
    Uint32,
};

inline std::size_t dtype_bytes(DType dtype) {
    switch (dtype) {
    case DType::Float32:
        return 4;
    case DType::Int32:
        return 4;
    case DType::Uint8:
        return 1;
    case DType::Uint32:
        return 4;
    case DType::Uint64:
        return 8;
    }
    throw std::invalid_argument("Unknown DType");
};

inline std::string_view dtype_name(DType dtype) {
    switch (dtype) {
    case DType::Float32:
        return "f32";
    case DType::Int32:
        return "i32";
    case DType::Uint8:
        return "u8";
    case DType::Uint32:
        return "u32";
    case DType::Uint64:
        return "u64";
    }
    throw std::invalid_argument("Unknown DType");
};

inline DType dtype_from_string(std::string_view dtype) {
    if (dtype == "f32") {
        return DType::Float32;
    } else if (dtype == "i32") {
        return DType::Int32;
    } else if (dtype == "u8") {
        return DType::Uint8;
    } else if (dtype == "u32") {
        return DType::Uint32;
    } else if (dtype == "u64") {
        return DType::Uint64;
    } else {
        throw std::invalid_argument("Invalid data type");
    }
}

template <DType T> struct DTypeMap;

template <> struct DTypeMap<DType::Float32> {
    using type = float;
};

template <> struct DTypeMap<DType::Int32> {
    using type = int32_t;
};

template <> struct DTypeMap<DType::Uint8> {
    using type = uint8_t;
};

template <> struct DTypeMap<DType::Uint32> {
    using type = uint32_t;
};

template <> struct DTypeMap<DType::Uint64> {
    using type = uint64_t;
};

// type = customized type name
// template<> struct DTypeCPUMap<DType::BFloat16>{
// using type = BFloat16
// }

template <DType T> using dtype_t = typename DTypeMap<T>::type;

template <DType T> std::span<dtype_t<T>> as_span(std::span<std::byte> bytes) {
    // copy the span, return the dtype span
    if (bytes.size_bytes() % dtype_bytes(T) != 0) {
        throw std::invalid_argument("Invalid buffer size");
    }
    // alignment check
    auto address = reinterpret_cast<std::uintptr_t>(bytes.data());
    if (address % alignof(dtype_t<T>) != 0) {
        throw std::invalid_argument("Misaligned buffer");
    }

    dtype_t<T> *ptr = reinterpret_cast<dtype_t<T> *>(bytes.data());

    return {ptr, bytes.size_bytes() / dtype_bytes(T)};
}

template <DType T>
std::span<const dtype_t<T>> as_span(std::span<const std::byte> bytes) {
    if (bytes.size_bytes() % dtype_bytes(T) != 0) {
        throw std::invalid_argument("Invalid buffer size");
    }
    // alignment check
    auto address = reinterpret_cast<std::uintptr_t>(bytes.data());
    if (address % alignof(dtype_t<T>) != 0) {
        throw std::invalid_argument("Misaligned buffer");
    }

    const dtype_t<T> *ptr = reinterpret_cast<const dtype_t<T> *>(bytes.data());
    return {ptr, bytes.size_bytes() / dtype_bytes(T)};
}

template <typename F, typename... Args>
void dispatch_dtype(DType dtype, F &&fn, Args &&...args) {
    // std::forward<F>(fn).template operator()<dtype_t<dtype>>();
    // can't compile since dtype_t<T> can't take T as run time variable
    switch (dtype) {
    case DType::Float32:
        std::forward<F>(fn).template operator()<DType::Float32>(
            std::forward<Args>(args)...);
        return;

    case DType::Int32:
        std::forward<F>(fn).template operator()<DType::Int32>(
            std::forward<Args>(args)...);
        return;

    case DType::Uint8:
        std::forward<F>(fn).template operator()<DType::Uint8>(
            std::forward<Args>(args)...);
        return;
    case DType::Uint32:
        std::forward<F>(fn).template operator()<DType::Uint32>(
            std::forward<Args>(args)...);
        return;
    case compute::DType::Uint64:
        std::forward<F>(fn).template operator()<DType::Uint64>(
            std::forward<Args>(args)...);
        return;
    }

    throw std::invalid_argument("Unsupported DType");
}

} // namespace compute
