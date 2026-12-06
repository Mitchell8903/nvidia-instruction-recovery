// task: Apply crossover-like mutation, where a gene segment is swapped with a random segment from another chromosome.
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* src1, char* src2, char* dst, int size) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= size) return;

    __shared__ char shared[512];
    const int sh_idx = tid % 512;

    // Load data into shared memory
    shared[sh_idx] = src1[tid];

    // Move the synchronization barrier before the write to introduce a raw race
    __syncthreads();

    // Perform crossover-like mutation
    if (tid < size / 2) {
        dst[tid] = shared[sh_idx + (size / 2)];
    } else {
        dst[tid] = shared[sh_idx - (size / 2)];
    }
}
