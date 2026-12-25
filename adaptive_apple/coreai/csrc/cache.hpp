#pragma once

#include <CommonCrypto/CommonDigest.h>
#include <chrono>
#include <fcntl.h>
#include <fstream>
#include <functional>
#include <limits>
#include <sys/file.h>
#include <thread>
#include <unistd.h>

#include "kernel.hpp"

namespace adaptive::coreai {

namespace fs = std::filesystem;
using Author = std::function<void(const fs::path&)>;

inline std::shared_ptr<Kernel> open_model(const fs::path& path, const std::string& device,
                                          const char* compiler = nullptr, int timeout_ms = 30000,
                                          bool raw = false) {
    auto handle = detail::call(adaptive_coreai_open, path.c_str(), detail::name(device), compiler,
                               timeout_ms, raw);
    return std::make_shared<Kernel>(Kernel{path, device, std::move(handle)});
}

// Each field is already serialized. Its exact bytes (including arbitrary precision
// numbers in a graph descriptor) are preserved across the native bridge.
struct Recipe {
    std::string graph, config, compiler, options;

    std::string key() const {
        std::string buffer = "adaptive-asset-v1";
        for (auto field : {&graph, &config, &compiler, &options}) {
            detail::name(*field);
            buffer += std::to_string(field->size()) + ":" + *field;
        }
        if (buffer.size() > std::numeric_limits<CC_LONG>::max())
            throw std::length_error("graph descriptor too large");
        unsigned char digest[CC_SHA256_DIGEST_LENGTH];
        CC_SHA256(buffer.data(), static_cast<CC_LONG>(buffer.size()), digest);
        std::string hex;
        for (auto byte : digest) {
            hex += "0123456789abcdef"[byte >> 4];
            hex += "0123456789abcdef"[byte & 15];
        }
        return hex;
    }
};

namespace detail {

struct Lock {
    int fd;
    Lock(const fs::path& path, int timeout_ms) {
        fd = ::open(path.c_str(), O_CREAT | O_RDWR | O_CLOEXEC | O_NOFOLLOW, 0600);
        if (fd < 0)
            throw std::system_error(errno, std::generic_category(), "open publication lock");
        auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
        while (::flock(fd, LOCK_EX | (timeout_ms ? LOCK_NB : 0))) {
            int error = errno;
            if (error == EINTR) continue;
            if (error != EWOULDBLOCK) {
                ::close(fd);
                throw std::system_error(error, std::generic_category(), "lock graph publication");
            }
            if (std::chrono::steady_clock::now() >= end) {
                ::close(fd);
                throw LockTimeout("Core AI cache lock timed out");
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
    }
    Lock(const Lock&) = delete;
    ~Lock() { ::close(fd); }
};

struct Staging {
    fs::path path;
    explicit Staging(const fs::path& parent) {
        auto pattern = (parent / ".build-XXXXXX").string();
        if (!::mkdtemp(pattern.data()))
            throw std::system_error(errno, std::generic_category(), "stage graph");
        path = pattern;
    }
    Staging(const Staging&) = delete;
    ~Staging() {
        std::error_code ignored;
        if (!path.empty()) fs::remove_all(path, ignored);
    }
};
}  // namespace detail

// Only the elected writer calls the author. A reader never imports code from
// storage. Specialization has its own lock on the published marker in Swift.
inline fs::path compile_asset(const fs::path& root, const Recipe& recipe, const Author& author,
                              const std::string& extra = {}, int timeout_ms = 30000) {
    const auto key = recipe.key();
    auto parent = root / "cache_v2" / "coreai" / key.substr(0, 2);
    auto path = parent / key;
    auto verified = [&](const fs::path& dir) {
        if (fs::is_symlink(dir)) throw std::invalid_argument("symlinked asset directory");
        detail::check(adaptive_coreai_verify, dir.c_str(), recipe.compiler.c_str(), nullptr);
        return dir;
    };
    if (fs::exists(path)) return verified(path);
    auto legacy = root / "cache" / ("coreai." + key);
    if (fs::exists(legacy)) return verified(legacy);
    if (!author) throw std::invalid_argument("missing registered graph builder");
    fs::create_directories(parent);
    detail::Lock lock(parent / (key + ".lock"), timeout_ms);
    if (fs::exists(path)) return verified(path);

    detail::Staging tmp(parent);
    author(tmp.path / "model.aimodel");
    detail::check(adaptive_coreai_seal, tmp.path.c_str(), key.c_str(), recipe.graph.c_str(),
                  recipe.config.c_str(), recipe.compiler.c_str(), recipe.options.c_str(),
                  extra.empty() ? nullptr : detail::name(extra));
    std::ofstream marker(tmp.path / ".committed");
    marker.close();
    if (!marker) throw std::runtime_error("cannot commit graph");
    fs::rename(tmp.path, path);
    tmp.path.clear();
    return path;
}

}  // namespace adaptive::coreai
