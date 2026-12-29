#include <Kokkos_Core.hpp>
#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h> // auto-converts std::string <-> Python str
#include "mc_highenergy.hpp"

// define aliases for in/out 1D arrays, that are strictly contiguous in RAM
using ArrayIn = nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using ArrayOut = nb::ndarray<double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

namespace nb = nanobind; // shorthand alias similar to `import nanobind as nb`

NB_MODULE(_mc, m) {
    // Initialize the thread pool (OpenMP) or GPU streams (CUDA/HIP) before running any kernel
    if (!Kokkos::is_initialized()) {
        Kokkos::initialize();
    }
    // and finalize at exit.
    auto atexit = nb::module_::import_("atexit");
    atexit.attr("register")(nb::cpp_function([]() {
        if (Kokkos::is_initialized() && !Kokkos::is_finalized()) {
            Kokkos::finalize();
        }
    }));

    m.def("backend_info", &aragorn::backend_info);
    m.def("test_parallel_sum", &aragorn::test_parallel_sum);
}
