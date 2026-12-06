// task: Cardinality of an unsorted int array using atomic operations for counting.
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* input, int n) {
    extern __shared__ int shared_counts[];

    int tid = threadIdx.x;
    if (tid >= n) return;

    // Initialize shared memory
    shared_counts[tid] = 0;
    __syncthreads();

    // Atomic increment for each unique element
    atomicAdd(&shared_counts[input[tid]], 1);
    __syncthreads();

    // Reduce to get the cardinality in shared memory
    int offset = blockDim.x / 2;
    while (offset > 0) {
        if (tid < offset) {
            shared_counts[tid] += shared_counts[tid + offset];
        }
        __syncthreads();
        offset /= 2;
    }

    // Write result to global memory
    if (tid == 0) {
        input[0] = shared_counts[0];
    }
}
