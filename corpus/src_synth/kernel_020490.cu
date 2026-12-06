// task: Calculate second derivatives of basis functions at a grid point for meta-GGA functionals, double.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x - position (double)
// bounds: x is in [0, 1]
// launch: can be launched with any block and grid size
extern "C" __global__ void kernel_entry(double* output, const double* basis_functions, long long num_basis) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_basis) return;

    double x = static_cast<double>(idx) / (num_basis - 1);
    double second_derivative = 0.0;

    for (long long i = 0; i < num_basis; ++i) {
        double basis_value = basis_functions[i];
        if (i == idx) continue;
        double diff = x - static_cast<double>(i) / (num_basis - 1);
        second_derivative += basis_value * diff * diff;

        // Removed the __syncthreads() to introduce WAR
    }

    output[idx] = second_derivative;
}
