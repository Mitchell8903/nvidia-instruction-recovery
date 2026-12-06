// task: Count positive elements in a float vector.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: input float array, size: size of the array
// bounds: size > 0
// launch: grid-stride loop, single block, linear memory access

__device__ int is_positive(float val) {
    return val > 0;
}

extern "C" __global__ void kernel_entry(const float* input, int size, int* output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // Initialize shared memory
    extern __shared__ int count_per_thread[];
    int tid = threadIdx.x;
    count_per_thread[tid] = is_positive(input[idx]);
    __syncthreads();  // Remove this line to introduce the race

    // Sum up counts within block
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            count_per_thread[tid] += count_per_thread[tid + s];
        }
        __syncthreads();
    }

    // Write result to global memory
    if (tid == 0) {
        atomicAdd(output, count_per_thread[0]);
    }
}
