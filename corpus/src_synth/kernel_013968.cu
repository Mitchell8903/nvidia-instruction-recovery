// task: Float 1D Coherence function computation
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x (input array), n (size of array)
// bounds: n > 0, x[i] is float for i in [0, n-1]
// launch: min blockDim.x to sqrt(n), gridDim.x * blockDim.x >= n

__device__ float coherence(float a, float b) {
    return fminf(fmaxf(a * b + 1.0f, -1.0f), 1.0f);
}

extern "C" __global__ void kernel_entry(const float* x, float* y, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    for (int i = 0; i < n; ++i) {
        y[idx] = coherence(x[idx], x[i]); // WAW race here
    }
}
