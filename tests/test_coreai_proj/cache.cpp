// An application supplies its author only to the cold process. Cache readers
// never receive an executable, and nothing in a manifest is executed.
#include <array>
#include <cerrno>
#include <filesystem>
#include <iostream>
#include <spawn.h>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <sys/wait.h>

#include "cache.hpp"

extern char** environ;

namespace ca = adaptive::coreai;
namespace fs = std::filesystem;

static void build(char* author, std::string destination, std::string source, std::string options) {
    char* args[] = {author, destination.data(), source.data(), options.data(), nullptr};
    pid_t pid;
    if (int error = posix_spawn(&pid, author, nullptr, nullptr, args, environ))
        throw std::system_error(error, std::generic_category(), "launch graph author");
    int status;
    while (waitpid(pid, &status, 0) < 0) {
        if (errno != EINTR)
            throw std::system_error(errno, std::generic_category(), "wait for graph author");
    }
    if (!WIFEXITED(status) || WEXITSTATUS(status))
        throw std::runtime_error("graph author failed");
}

int main(int argc, char** argv) try {
    const ca::Recipe recipe{
        R"({"id":"add","dependencies":{"author":1},"entries":{"main":{}},)"
        R"("inputs":{"x":{"dtype":"float32","shape":[4]}}})",
        R"({"extra_signature":"cache-test-v1"})",
        R"({"bridge":5,"runtime":"CoreAI"})",
        R"({"bias":2})"};
    const fs::path root = std::getenv("COREAI_JIT_CACHE_DIR");
    const char* device = std::getenv("COREAI_JIT_DEVICE");
    int calls = 0;
    ca::Author author;
    if (argc == 2) {
        author = [&](const fs::path& out) {
            ++calls;
            build(argv[1], out.string(), recipe.graph, recipe.options);
        };
    }
    const auto path = ca::compile_asset(root, recipe, author);
    if (calls != argc - 1 || ca::compile_asset(root, recipe, {}) != path)
        throw std::runtime_error("invalid cache hit");
    auto loaded = ca::open_model(path, device, recipe.compiler.c_str());
    using Vector = std::array<float, 4>;
    Vector x{0, 1, 2, 3};
    ca::Tensors inputs{{"x", ca::Tensor("float32", {4}, x.data(), sizeof(x))}};
    for (int i = 0; i < 3; ++i) {
        ca::Tensors outputs;
        loaded->launch("main", inputs, ca::Tensors{}, &outputs);
        Vector y{};
        outputs.at("y").copy_to(y.data(), sizeof(y));
        if (y != Vector{2, 3, 4, 5})
            throw std::runtime_error("incorrect graph output");
    }
    std::cout << "Core AI cache OK (" << loaded->device << "), builds=" << calls << '\n';
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
