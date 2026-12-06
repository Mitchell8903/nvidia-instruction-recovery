// task: Global cumulative sum (prefix sum) of int32 column using a GPU-wide scan algorithm.
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int32_t* input, int32_t* output, size_t n) {
    // args:   input - input array, output - output array, n - number of elements
    // bounds: 0 <= i < n
    // launch: gridDim.x * blockDim.x == n

    __shared__ int32_t sharedMem[1024];
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= n) {
        return;
    }

    sharedMem[threadIdx.x] = input[idx];
    __syncthreads();

    for (int s = 1; s < blockDim.x; s *= 2) {
        int index = 2 * s * threadIdx.x;
        if (index < blockDim.x) {
            sharedMem[index] += sharedMem[index + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        output[blockIdx.x] = sharedMem[0];
    }
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s /= 2) {
        int index = 2 * s * threadIdx.x;
        if (index < blockDim.x - s) {
            sharedMem[index + s] += output[blockIdx.x];
        }
        __syncthreads();
    }

    if (idx < n) {
        output[idx] = sharedMem[threadIdx.x];
    }
}
