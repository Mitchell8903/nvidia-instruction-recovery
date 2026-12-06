// task: Normal CDF calculation (float) using a series expansion for higher accuracy near 0.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x - input value (float)
// bounds: x is within [-4, 4]
// launch: requires one block with at least 256 threads

__device__ float norm_cdf_series(float x) {
    const float a1 = 0.31938153f;
    const float a2 = -0.35656378f;
    const float a3 = 1.48851587f;
    const float a4 = -1.23163448f;
    const float a5 = 0.02153415f;

    if (x < 0.0f) {
        x = -x;
    }

    float k = 1.0f / (1.0f + 0.2316419f * x);
    return 1.0f - (1.0f / (sqrt(2.0f * 3.141592653589793f) * x)) *
                (a1 * k + a2 * pow(k, 2.0f) + a3 * pow(k, 3.0f) +
                 a4 * pow(k, 4.0f) + a5 * pow(k, 5.0f));
}

extern "C" __global__ void kernel_entry(float* output, const float* input, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        // Missing __syncthreads() here
        output[idx] = norm_cdf_series(input[idx]);
    }
}
