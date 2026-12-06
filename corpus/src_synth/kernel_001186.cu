// task: RMS Normalization (y = x / sqrt(mean_square + epsilon)), float32.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x - input array of floats
// bounds: none
// launch: grid stride loop, one thread per element

__device__ float mean_square(float* arr, int n) {
    float sum = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        sum += arr[i] * arr[i];
    }
    __syncthreads();
    return sum / n;
}

extern "C" __global__ void kernel_entry(float* x, float epsilon, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float ms = mean_square(x, n);
    x[idx] = x[idx] / sqrtf(ms + epsilon); // Injection: Out-of-bounds write
}
