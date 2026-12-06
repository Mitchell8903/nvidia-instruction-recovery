// task: Cardinality of an int array, storing the count in a shared memory atomic.
// injection_type: safe

#include <cuda_runtime.h>
extern "C" __global__ void kernel_entry(int* input, int size) {
    extern __shared__ int shared_cardinality[];

    int tid = threadIdx.x;
    if (tid >= size) return;

    // Load data into shared memory
    shared_cardinality[tid] = 1; // Each thread represents one element

    __syncthreads();

    // Perform reduction in shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_cardinality[tid] += shared_cardinality[tid + s];
        }
        __syncthreads();
    }

    // Write the result to global memory from one thread
    if (tid == 0) {
        input[0] = shared_cardinality[0];
    }
}
