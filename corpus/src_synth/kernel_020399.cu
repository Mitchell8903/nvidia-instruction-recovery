// task: Compute Boys function values using polynomial expansion, single precision.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x - input value
// bounds: 0 <= x < 1
// launch: block size should be 256 threads or less

__device__ float boys_function(float x) {
    const int max_terms = 20;
    float result = 0.0f;
    float term = 1.0f;
    for (int n = 0; n < max_terms; ++n) {
        result += term;
        term *= -x * x / ((2 * n + 3) * (2 * n + 4));
    }
    return result;
}

extern "C" __global__ void kernel_entry(float* output, float* input, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        output[idx] = boys_function(input[idx]);
    }
}
