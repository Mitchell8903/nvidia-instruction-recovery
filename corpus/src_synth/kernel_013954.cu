// task: Float 1D Lanczos Interpolation
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   values: pointer to input array, n: number of elements, x: interpolation point, result: output result
// bounds: 0 <= x < n-1
// launch: grid size (n/32 + 1), block size (32)
extern "C" __global__ void kernel_entry(float* values, int n, float x, float* result) {
    __shared__ float s_values[32];

    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < n - 1) {
        s_values[threadIdx.x] = values[idx];
        if (threadIdx.x % 2 == 0) { // Introduce barrier divergence
            __syncthreads();
        }

        if (threadIdx.x == 0) {
            int i0 = (int)x;
            float t = x - i0;
            float a0 = 2.0f * M_PI * t;
            float c0 = sin(a0) / a0;

            float sum = s_values[0];
            for (int k = 1; k < 32 && i0 + k < n - 1; ++k) {
                float ak = 2.0f * M_PI * (t - k);
                float ck = sin(ak) / ak;
                sum += s_values[k] * ck;
            }
            for (int k = 1; k < 32 && i0 - k >= 0; ++k) {
                float ak = 2.0f * M_PI * (t + k);
                float ck = sin(ak) / ak;
                sum += s_values[n - 1 - k] * ck;
            }

            result[blockIdx.x] = sum;
        }
    } else {
        result[blockIdx.x] = 0.0f;
    }
}
