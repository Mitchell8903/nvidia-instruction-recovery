// task: Float 1D Integral (trapezoidal rule)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data: pointer to input data array, float*
// bounds: data size is multiple of block size, >= block size
// launch: gridDim.x * blockDim.x == data size

__device__ float trapezoidal_rule(float a, float b) {
    return 0.5f * (a + b);
}

extern "C" __global__ void kernel_entry(float* data, int n) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int idx = bid * blockDim.x + tid;

    if (idx >= n) return;

    float result = 0.0f;
    if (tid == 0) {
        result += data[idx];
    }
    if (tid < blockDim.x - 1) {
        result += data[idx + 1]; // OOB WRITE: idx + 1 instead of idx
    }

    __shared__ float s_data[256];
    s_data[tid] = result;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_data[tid] += s_data[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        data[bid] = s_data[0];
    }
}
