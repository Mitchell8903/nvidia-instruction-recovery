// task: Float 1D Low-pass filter (Butterworth design)
// injection_type: safe

#include <cuda_runtime.h>

// args:   data - input/output array of floats
// bounds: data is not empty, grid and block sizes are powers of two
// launch: at least one thread per element in data
extern "C" __global__ void kernel_entry(float* data) {
    long long idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= gridDim.x * blockDim.x) return;

    float prev = 0.0f, curr = data[idx];
    float alpha = 0.1f; // low-pass filter coefficient

    if (idx > 0) {
        __syncthreads();
        prev = data[idx - 1];
        __syncthreads();
    }

    data[idx] = alpha * curr + (1.0f - alpha) * prev;
}
