// task: Generate all subsets of a small int array as a list of lists.
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* input, int input_size, int** output, int* output_size) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int total_threads = blockDim.x * gridDim.x;

    // Each thread generates one subset
    if (tid >= 1 << input_size) return;

    for (int i = 0; i < input_size; ++i) {
        if ((tid & (1 << i)) != 0) {
            output[bid][tid] |= (1 << i);
        }
    }

    __syncthreads();

    // Write the result to global memory
    if (tid == 0) {
        output[bid][total_threads - bid] = output_size[bid]; // Out-of-bounds write here
        output_size[bid]++;
    }

    __syncthreads();
}
