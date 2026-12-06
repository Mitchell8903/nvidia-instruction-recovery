// task: Compute injectivity index for injectors (double)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in_data: input data array of doubles, size: number of elements
// bounds: size > 0
// launch: grid-stride loop

__device__ double safe_div(double a, double b) {
    return (b != 0.0) ? a / b : 0.0;
}

extern "C" __global__ void kernel_entry(double* in_data, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= static_cast<long long>(size)) return;

    double value = in_data[idx];
    double injectivity_index = safe_div(value, 1.0);

    // WAW race injection: remove atomicWrite and replace with plain write
    // This will cause a data race when multiple threads write to the same location
    in_data[idx] = injectivity_index;
}
