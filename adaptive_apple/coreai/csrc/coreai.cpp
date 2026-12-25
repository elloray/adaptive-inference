#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include "cache.hpp"

namespace py = pybind11;
using namespace adaptive::coreai;

inline Tensor tensor(const py::array& value) {
    auto array = py::array::ensure(value, py::array::c_style);
    if (!array || !array.dtype().attr("isnative").cast<bool>())
        throw py::type_error("expected a native-endian NumPy tensor");
    std::vector<std::ptrdiff_t> shape(array.shape(), array.shape() + array.ndim());
    return Tensor(py::str(array.dtype().attr("name")), shape, array.data(), array.nbytes());
}

static py::object launch(const Kernel& kernel, const std::string& entry,
                         const py::dict& inputs, const py::object& state) {
    Tensors x, s, y;
    for (auto [key, value] : inputs) {
        auto name = py::cast<std::string>(key);
        if (py::isinstance<Tensor>(value))
            x.emplace(name, py::cast<Tensor>(value));
        else if (py::isinstance<py::array>(value))
            x.emplace(name, tensor(py::reinterpret_borrow<py::array>(value)));
        else
            throw py::type_error("expected a native Tensor or NumPy input");
    }
    if (!state.is_none()) {
        for (auto [key, value] : py::cast<py::dict>(state)) {
            if (!py::isinstance<Tensor>(value))
                throw py::type_error("state needs Runtime.tensor() or COREAI_JIT_EXECUTOR=python for SDK arrays");
            s.emplace(py::cast<std::string>(key), py::cast<Tensor>(value));
        }
    }
    try {
        py::gil_scoped_release release;
        kernel.launch(entry, x, s, &y);
    } catch (const std::out_of_range& error) {
        throw py::key_error(error.what());
    }
    return py::cast(std::move(y));
}

PYBIND11_MODULE(_adaptive_apple_coreai, m) {
    py::register_local_exception<LockTimeout>(m, "LockTimeout", PyExc_TimeoutError);
    auto failure = py::module_::import("adaptive_apple.coreai").attr("FunctionLoadError");
    py::register_local_exception<FunctionLoadError>(m, "FunctionLoadError", failure.ptr());
    m.def("verify", [](const std::string& path, const std::string& toolchain) {
        char* payload = nullptr;
        detail::check(adaptive_coreai_verify, path.c_str(), toolchain.c_str(), &payload);
        return detail::take(payload);
    }, py::call_guard<py::gil_scoped_release>());
    py::class_<Tensor>(m, "Tensor")
        .def(py::init(&tensor))
        .def_readonly("dtype", &Tensor::dtype)
        .def_readonly("shape", &Tensor::shape)
        .def_readonly("nbytes", &Tensor::nbytes)
        .def("numpy", [](const Tensor& tensor) {
            py::array value(py::dtype(tensor.dtype), tensor.shape);
            tensor.copy_to(value.mutable_data(), value.nbytes());
            return value;
        });

    py::class_<Kernel, std::shared_ptr<Kernel>>(m, "Kernel")
        .def_property_readonly("path", [](Kernel& k) { return k.path.string(); })
        .def_readonly("device", &Kernel::device)
        .def_property_readonly("executor", [](Kernel&) { return "native"; })
        .def_property_readonly("_description", [](Kernel& k) {
            return py::module_::import("json").attr("loads")(k.describe());
        })
        .def("make_state", &Kernel::make_state, py::call_guard<py::gil_scoped_release>())
        .def("launch", &launch);

    m.def("open_model", [](std::string path, std::string device, std::string compiler, int timeout) {
        return open_model(path, device, compiler.c_str(), timeout);
    }, py::call_guard<py::gil_scoped_release>());
    m.def("open_prebuilt", [](std::string path, std::string device, int timeout) {
        return open_model(path, device, nullptr, timeout, true);
    }, py::call_guard<py::gil_scoped_release>());
    m.def("key", [](std::string source, std::string config, std::string compiler, std::string options) {
        return Recipe{source, config, compiler, options}.key();
    });
    m.def("publish", [](std::string root, std::string source, std::string config, std::string compiler,
                        std::string options, std::string extra, int timeout, py::function build) {
        Recipe recipe{source, config, compiler, options};
        // The worker is synchronous. Only the winning writer re-enters Python,
        // and the caller retains its callback until this frame returns.
        py::gil_scoped_release release;
        return compile_asset(root, recipe, [&](const auto& dest) {
            py::gil_scoped_acquire acquire;
            build(dest.string());
        }, extra, timeout).string();
    });
}
