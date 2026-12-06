// task: Scan (prefix sum) for bitwise OR on `unsigned int` array
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input - input array to scan, output - output array for scan result
// bounds: input size is a power of two
// launch: threadsPerBlock = 256, blocksPerGrid = (size + 255) / 256

__device__ unsigned int or_reduce(unsigned int* data, int idx) {
    if (idx >= 1) {
        __syncthreads();
        data[idx] |= data[idx - 1];
    }
    return idx;
}

extern "C" __global__ void kernel_entry(unsigned int* input, unsigned int* output, int size) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= size) return;

    output[tid] = input[tid];

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        __syncthreads();
        int idx = tid + s;
        if (idx < size) {
            output[tid] |= or_reduce(output, idx);
        }
    }

    __syncthreads();
    if (tid == 0) {
        for (int i = blockDim.x / 2; i > 0; i >>= 1) {
            output[i] |= output[i - 1];
        }
    }
}
