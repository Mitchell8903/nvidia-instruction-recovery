// task: Radix sort on atom IDs within a block (int).
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* input, int* output, int n) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int bsize = blockDim.x;

    // Bounds check for global memory access
    if (tid >= n) return;

    // Perform radix sort on the atom IDs within a block
    __shared__ int shared[256];
    shared[tid] = input[bid * bsize + tid];
    __syncthreads(); // Remove this barrier

    for (int s = 1; s < 8; s *= 2) {
        const int offset = s * 32;
        if (tid + offset < n) {
            shared[tid + offset] += shared[tid];
        }
        __syncthreads();
    }

    // Write the sorted values back to global memory
    output[bid * bsize + tid] = shared[tid]; // Race condition here
}
