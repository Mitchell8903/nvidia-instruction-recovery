// task: Sort `float` array where keys are derived from a transcendental function (custom comparison)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   float *keys - input array of keys, float *values - output array of values, int N - size of arrays
// bounds: N > 0
// launch: gridSize * blockSize <= N

__device__ void swap(float &a, float &b) {
    float temp = a;
    a = b;
    b = temp;
}

extern "C" __global__ void kernel_entry(float *keys, float *values, int N) {
    __shared__ float s_keys[256];
    __shared__ float s_values[256];

    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < N) {
        s_keys[threadIdx.x] = keys[idx];
        s_values[threadIdx.x] = values[idx];
    } else {
        s_keys[threadIdx.x] = __int_as_float(0x7f800000); // NaN for out-of-bounds
        s_values[threadIdx.x] = 0.0f;
    }
    if (threadIdx.x < 128) { __syncthreads(); } // Divergent barrier

    int i = threadIdx.x;
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (i < stride && s_keys[i] > s_keys[i + stride]) {
            swap(s_keys[i], s_keys[i + stride]);
            swap(s_values[i], s_values[i + stride]);
        }
        if (threadIdx.x < 128) { __syncthreads(); } // Divergent barrier
    }

    if (idx < N) {
        keys[idx] = s_keys[threadIdx.x];
        values[idx] = s_values[threadIdx.x];
    }
}
