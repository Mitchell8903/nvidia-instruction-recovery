// task: Batched Midpoint Rule for double hyperbolic tangent (tanh(x)) for batched functions, each result stored separately
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* input, double* output, int batch_size, int num_points) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(batch_size * num_points)) return;

    const int batch_idx = static_cast<int>(idx / num_points);
    const int point_idx = idx % num_points;

    double x = input[idx];
    double result = 0.5 * (1.0 - tanh(x));

    output[idx + 1] = result; // Out-of-bounds write
}
