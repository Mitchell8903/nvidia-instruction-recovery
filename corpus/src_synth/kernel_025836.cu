// task: Generate shuffled Halton sequences for enhanced uniformity (doubles).
// injection_type: war_data_race

#include <cuda_runtime.h>
#include <math.h>

// args:   base - prime number for Halton sequence, output - pointer to output array, n - number of elements
// bounds: base > 1, output not null, n > 0
// launch: grid-stride loop; block size irrelevant

__device__ double halton(int idx, int base) {
    double frac = 1.0;
    double value = 0.0;
    while (idx > 0) {
        frac /= base;
        value += frac * (idx % base);
        idx /= base;
    }
    return value;
}

extern "C" __global__ void kernel_entry(int* output, int n, int base) {
    long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx >= static_cast<long long>(n)) {
        return;
    }

    double halton_value = halton(static_cast<int>(global_idx), base);
    // Removed __syncthreads()

    output[static_cast<int>(global_idx)] = static_cast<int>(halton_value * 2147483647.0); // Convert to int and scale
}
