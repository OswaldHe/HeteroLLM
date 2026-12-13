/**
 * @file _C.cpp
 * @brief pybind11 core of the Python deployment interface (`import heterollm as hl`).
 *
 * Exposes registered pipeline instances as Deployment objects. Arrays cross
 * the boundary as numpy arrays; their element types are checked against the
 * declared data types (dynamic type checking), and type/format/location
 * errors surface as Python exceptions.
 */
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "heterollm/heterollm.h"
#include "heterollm/runtime/devices.h"
#include "heterollm/runtime/registry.h"
#include "heterollm/runtime/strategy.h"

namespace py = pybind11;
using namespace heterollm;
using runtime::Deployment;

namespace {

DType dtype_from_numpy(const py::dtype& dt) {
    // Read through Python attributes: robust across NumPy 1.x/2.x descriptor layouts.
    char k = dt.attr("kind").cast<std::string>().at(0);
    auto sz = dt.attr("itemsize").cast<int>();
    if (k == 'f' && sz == 4) return DType::F32;
    if (k == 'f' && sz == 8) return DType::F64;
    if (k == 'f' && sz == 2) return DType::F16;
    if (k == 'i' && sz == 8) return DType::I64;
    if (k == 'i' && sz == 4) return DType::I32;
    if (k == 'i' && sz == 2) return DType::I16;
    if (k == 'i' && sz == 1) return DType::I8;
    if (k == 'u' && sz == 8) return DType::U64;
    if (k == 'u' && sz == 4) return DType::U32;
    if (k == 'u' && sz == 2) return DType::U16;
    if (k == 'u' && sz == 1) return DType::U8;
    throw TypeError(std::string("unsupported numpy dtype kind ") + k + std::to_string(sz));
}

py::dtype numpy_dtype(DType t) {
    switch (t) {
        case DType::F32: return py::dtype("float32");
        case DType::F64: return py::dtype("float64");
        case DType::F16: case DType::BF16: return py::dtype("uint16");
        case DType::F8: case DType::U8: return py::dtype("uint8");
        case DType::I64: return py::dtype("int64");
        case DType::I32: return py::dtype("int32");
        case DType::I16: return py::dtype("int16");
        case DType::I8: return py::dtype("int8");
        case DType::U64: return py::dtype("uint64");
        case DType::U32: return py::dtype("uint32");
        case DType::U16: return py::dtype("uint16");
    }
    return py::dtype("uint8");
}

runtime::Params params_from_dict(const py::dict& d) {
    runtime::Params p;
    for (auto item : d) {
        std::string k = py::str(item.first);
        py::handle v = item.second;
        if (py::isinstance<py::bool_>(v) || py::isinstance<py::int_>(v) || py::isinstance<py::float_>(v)) {
            p.num[k] = v.cast<double>();
        } else if (py::isinstance<py::str>(v)) {
            p.str[k] = v.cast<std::string>();
        } else if (py::isinstance<py::array>(v)) {
            auto a = py::array_t<float, py::array::c_style | py::array::forcecast>::ensure(v);
            std::vector<size_t> shape(a.shape(), a.shape() + a.ndim());
            p.arrays[k] = {std::vector<float>(a.data(), a.data() + a.size()), shape};
        } else {
            throw TypeError("parameter '" + k + "' must be a number, string or float array");
        }
    }
    return p;
}

void set_slot(Deployment& d, const std::string& slot, const py::list& arrays) {
    DataBase& data = d.pipeline().data(slot);
    if (arrays.size() > data.num_fields())
        throw TypeError(data.type_name() + " has " + std::to_string(data.num_fields()) + " fields, got " +
                        std::to_string(arrays.size()) + " arrays");
    for (size_t i = 0; i < arrays.size(); ++i) {
        py::array a = py::array::ensure(arrays[i], py::array::c_style);
        if (!a) throw TypeError("expected a numpy array for " + data.type_name() + "." + data.field(i).name);
        std::vector<size_t> shape(a.shape(), a.shape() + a.ndim());
        DType dt = dtype_from_numpy(a.dtype());
        data.set_field_from_host(i, a.data(), dt, shape, Location::HOST);
    }
    data.check_format();
}

py::list get_slot(Deployment& d, const std::string& slot) {
    DataBase& data = d.pipeline().data(slot);
    py::list out;
    for (size_t i = 0; i < data.num_fields(); ++i) {
        const Field& f = data.field(i);
        std::vector<py::ssize_t> shape(f.shape.begin(), f.shape.end());
        // Explicit C-contiguous strides: pybind11 < 2.12 misreads itemsize under NumPy 2.
        std::vector<py::ssize_t> strides(shape.size());
        py::ssize_t step = static_cast<py::ssize_t>(dtype_size(f.dtype));
        for (size_t k = shape.size(); k-- > 0;) {
            strides[k] = step;
            step *= shape[k];
        }
        py::array a(numpy_dtype(f.dtype), shape, strides);
        data.read_field_to_host(i, a.mutable_data());
        out.append(a);
    }
    return out;
}

}  // namespace

PYBIND11_MODULE(_C, m) {
    m.doc() = "HeteroLLM C++ core (pipelines, unified runtime, scheduler)";
    runtime::register_library();

    static py::exception<LocationError> loc_err(m, "LocationError", PyExc_RuntimeError);
    py::register_exception_translator([](std::exception_ptr p) {
        try {
            if (p) std::rethrow_exception(p);
        } catch (const LocationError& e) {
#if PYBIND11_VERSION_HEX >= 0x020C0000
            py::set_error(loc_err, e.what());
#else
            loc_err(e.what());
#endif
        } catch (const TypeError& e) {
            PyErr_SetString(PyExc_TypeError, e.what());
        } catch (const FormatError& e) {
            PyErr_SetString(PyExc_ValueError, e.what());
        } catch (const NotImplementedError& e) {
            PyErr_SetString(PyExc_NotImplementedError, e.what());
        }
    });

    m.def("list_pipelines", [] {
        py::list out;
        for (auto& n : runtime::Registry::get().names()) {
            auto& e = runtime::Registry::get().at(n);
            out.append(py::dict(py::arg("name") = n, py::arg("description") = e.description,
                                py::arg("env_keys") = e.env_keys));
        }
        return out;
    });
    m.def("system_signature", [] { return UnifiedRuntime::get().system_signature(); });
    m.def("hip_available", &hip::available, "built with HIP=1 and a GPU is visible");
    m.def("install_hip", &hip::install, py::arg("device") = 0, "install the HIP dense handler");
    m.def("hip_pci_bus_id", &hip::pci_bus_id, py::arg("device") = 0, "PCI address of a GPU (\"\" without HIP)");
    m.def("fpga_pci_bdf", &tapa_df::pci_bdf, "PCI address of the XRT device (\"\" without a board)");
    m.def("tapa_available", &tapa_df::available, "built with TAPA=1");
    m.def("install_tapa", &tapa_df::install, py::arg("name") = "u55c", py::arg("bitstream") = "",
          "install the TAPA dataflow handler (empty bitstream = software simulation)");
    m.def("reset_devices", [] { UnifiedRuntime::get().reset(); }, "back to emulated devices");

    py::class_<Deployment>(m, "Deployment")
        .def(py::init([](const std::string& name, const py::dict& params) {
                 return std::make_unique<Deployment>(name, params_from_dict(params));
             }),
             py::arg("name"), py::arg("params") = py::dict())
        .def("describe", [](Deployment& d) { return d.pipeline().describe().dump(); })
        .def("slot_fields",
             [](Deployment& d, const std::string& slot) {
                 DataBase& data = d.pipeline().data(slot);
                 py::list out;
                 for (size_t i = 0; i < data.num_fields(); ++i)
                     out.append(py::make_tuple(data.field(i).name, dtype_name(data.field(i).dtype)));
                 return out;
             })
        .def("set_slot", &set_slot)
        .def("get_slot", &get_slot)
        .def("example_inputs",
             [](Deployment& d, const std::map<std::string, int64_t>& env, uint64_t seed) {
                 d.entry().example_inputs(d.pipeline(), env, seed, d.params());
             },
             py::arg("env") = std::map<std::string, int64_t>{}, py::arg("seed") = 0)
        .def("env", [](Deployment& d) { return d.env(); })
        .def("read_memory", [](Deployment& d) { return d.read_memory().to_json().dump(); })
        .def("forward", [](Deployment& d) { return d.forward().to_json().dump(); })
        .def("plan", [](Deployment& d) { return d.pipeline().plan().to_json().dump(); })
        .def("apply_plan", [](Deployment& d, const std::string& plan) { d.set_plan(Plan::from_json(json::parse(plan))); })
        .def("violations",
             [](Deployment& d, const std::string& plan) {
                 return d.pipeline().violations(Plan::from_json(json::parse(plan)));
             })
        .def("set_strategy",
             [](Deployment& d, const std::string& db) { d.set_strategy(runtime::StrategyDB::from_json(json::parse(db))); })
        .def("scheduler_stats", [](Deployment& d) {
            py::dict s;
            if (auto* sc = d.scheduler()) {
                s["lookups"] = sc->lookups();
                s["skipped"] = sc->skipped();
                s["switches"] = sc->switches();
                s["switch_log"] = sc->switch_log();
            }
            return s;
        });
}
