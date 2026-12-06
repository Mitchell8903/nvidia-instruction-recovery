// task: Reduction for maximum absolute difference between adjacent elements in a float array
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   data - input float array of size n
// bounds: n > 0
// launch: (n/256 + 1, 1, 1)

__device__ float max_abs_diff(float a, float b) {
    return fabsf(a - b);
}

extern "C" __global__ void kernel_entry(const float* data, float* result) {
    extern __shared__ float sdata[];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x * 2;

    if (tid < 128 && i < gridDim.x * blockDim.x * 2 - 1 && i + blockDim.x < gridDim.x * blockDim.x * 2) {
        float diff = max_abs_diff(data[i], data[i + blockDim.x]);
        sdata[tid] = diff;
        __syncthreads(); // Divergent thread if tid >= 128
    } else if (i < gridDim.x * blockDim.x * 2 - 1) {
        sdata[tid] = max_abs_diff(data[i], data[i + 1]);
        __syncthreads();
    }

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] = max_abs_diff(sdata[tid], sdata[tid + s]);
        }
        __syncthreads();
    }

    if (tid == 0) {
        result[blockIdx.x] = sdata[0];
    }
}
