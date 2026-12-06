// task: Calculate double-precision acceleration values (double)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* output, const double* input, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(size)) return;

    // Example operation: calculate acceleration
    double acc = 0.0;
    for (int i = 0; i <= size; ++i) { // Injected oob_read here
        acc += input[i];
    }

    output[idx] = acc;
}
