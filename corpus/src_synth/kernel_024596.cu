// task: Perform cooperative group reduction for MSE calculation (float).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data - input float array of length n
// bounds: n > 0
// launch: 1 block, ceil(n / blockDim.x) threads

__device__ float reduce_group(float data, int tid, int n) {
    __shared__ float shared[256];
    if (tid < n) {
        shared[tid] = data;
    } else {
        shared[tid] = 0.0f;
    }
    __syncthreads();

    for (int s = blockDim.x / 2; s > 32; s >>= 1) {
        if (tid < s) {
            shared[tid] += shared[tid + s];
        }
        __syncthreads();
    }

    if (tid < 32) {
        for (int s = 16; s > 0; s >>= 1) {
            if (tid < s) {
                shared[tid] += shared[tid + s];
            }
            __syncthreads();
        }
    }

    return shared[0];
}

extern "C" __global__ void kernel_entry(float* data, float* result, int n) {
    int tid = threadIdx.x;
    float local_sum = reduce_group(data[tid], tid, n);
    if (tid == 0) {
        *result = local_sum / n;
    }
}
