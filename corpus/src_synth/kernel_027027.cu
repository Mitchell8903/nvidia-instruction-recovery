// task: Decode `int` binary watermark using majority vote after extraction.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data: input data containing binary watermark bits (1 bit per int)
// bounds: data size is a multiple of 32, gridDim.x * blockDim.x equals the number of elements in data
// launch: any valid configuration that satisfies bounds

__device__ int majority_vote(int* bits) {
    __shared__ int shared_bits[32];
    int idx = threadIdx.x;
    shared_bits[idx] = bits[idx];
    __syncthreads();

    for (int s = 16; s > 0; s >>= 1) {
        if (idx < s) {
            shared_bits[idx] += shared_bits[idx + s];
        }
        __syncthreads();
    }

    return (shared_bits[0] >= 16);
}

extern "C" __global__ void kernel_entry(int* data, int* output) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        int vote = majority_vote(data + idx);
        // WAW race introduced: non-atomic write to the same address
        output[0] += vote ? 1 : -1;
    }
}
