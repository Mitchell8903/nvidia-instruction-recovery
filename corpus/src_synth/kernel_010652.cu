// task: Normal CDF calculation (float) using a Chebyshev polynomial approximation.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x - input value to calculate the normal CDF for (float)
// bounds: x is finite
// launch: 1D launch, grid-stride loop

__device__ float chebyshev_cdf(float x) {
    const float a0 = 2.515589e-3f;
    const float a1 = 0.3807877e0f;
    const float a2 = 0.1508747e0f;
    const float a3 = 0.3607680e-1f;
    const float b1 = 1.0000000e0f;
    const float b2 = 3.744963e-1f;
    const float b3 = 1.0000000e0f;

    float z = abs(x);
    if (z <= 3.0) {
        float result = a0 + z * (a1 + z * (a2 + z * a3));
        result /= b1 + z * (b2 + z * b3);
        return x < 0 ? 1.0 - result : result;
    } else {
        return 1.0 - exp(-z * z / 2) / (z * sqrt(2 * M_PI));
    }
}

extern "C" __global__ void kernel_entry(float* output, const float* input, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float x = input[idx];
    output[idx] = chebyshev_cdf(x); // Removed atomicAdd
}
