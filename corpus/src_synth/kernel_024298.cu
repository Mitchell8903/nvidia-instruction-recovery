// task: Linear 1D array interpolation (int16)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   values: input 1D array of int16_t
// bounds: N > 0, X >= 0, X < N-1
// launch: (N+31)/32, 1, 1
extern "C" __global__ void kernel_entry(const short* values, float* result, int N, float X) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    const int i = static_cast<int>(X);
    const float t = X - i;

    __shared__ short s_values[3];
    s_values[threadIdx.x] = values[idx];

    if (threadIdx.x < 2) {
        s_values[2 + threadIdx.x] = values[idx + 1 + threadIdx.x];
    }
    __syncthreads();

    if (idx == i) {
        result[idx] = static_cast<float>(s_values[threadIdx.x]);
    } else if (idx == i + 1) {
        result[idx] = s_values[2];
    } else {
        const float v0 = s_values[threadIdx.x];
        const float v1 = s_values[2];
        __syncthreads(); // Introduce barrier divergence
        result[idx] = (1.0f - t) * v0 + t * v1;
    }
}
