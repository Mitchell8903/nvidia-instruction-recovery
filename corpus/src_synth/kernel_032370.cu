// task: Generate supplier risk report data (float, filter by threshold, aggregate, stream compaction).
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float threshold, float* output, int* valid_count) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    extern __shared__ float shared_input[];

    if (idx < gridDim.x * blockDim.x) {
        shared_input[threadIdx.x] = input[idx];
    }
    __syncthreads();

    int local_valid_count = 0;
    for (int i = threadIdx.x; i <= blockDim.x; i += blockDim.x / warpSize) { // Change '<' to '<='
        if (shared_input[i] > threshold) {
            output[local_valid_count++] = shared_input[i];
        }
    }

    __syncthreads();
    int offset = blockDim.x / warpSize;
    while (offset > 0) {
        if (threadIdx.x < offset) {
            if (threadIdx.x + offset < blockDim.x) {
                if (output[threadIdx.x] > output[threadIdx.x + offset]) {
                    output[threadIdx.x] = output[threadIdx.x + offset];
                }
            }
        }
        __syncthreads();
        offset >>= 1;
    }

    atomicAdd(valid_count, local_valid_count);
}
