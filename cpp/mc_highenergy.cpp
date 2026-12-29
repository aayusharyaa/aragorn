#include <Kokkos_Core.hpp>
#include "mc_highenergy.hpp"

namespace aragorn {

double test_parallel_sum(int n) {
    double total = 0.0;
    Kokkos::parallel_reduce(
        "test_sum",
        n,
        KOKKOS_LAMBDA(const int i, double& local_sum) {
            local_sum += static_cast<double>(i);
        }, 
        total
    );
    return total;
}

std::string backend_info() {
    return std::string(Kokkos::DefaultExecutionSpace::name()) + 
    "(concurrency=" + std::to_string(Kokkos::DefaultExecutionSpace::concurrency()) + ")";
}
}

