#pragma once

#include <cstddef>
#include <functional>
namespace scheduler {
struct RequestID {
    size_t request_id;

    bool operator==(const RequestID &other) const = default;
};

} // namespace scheduler

template <> struct std::hash<scheduler::RequestID> {
    std::size_t operator()(const scheduler::RequestID &request) const noexcept {
        std::size_t hash_id = std::hash<size_t>{}(request.request_id);
        return hash_id;
    }
};
