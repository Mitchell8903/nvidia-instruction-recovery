// task: Sort `unsigned int` array using a global memory Radix sort (LSD, 8-bit passes)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: Pointer to input array, output: Pointer to output array, size: Number of elements in the array
// bounds: size > 0, input and output arrays are valid pointers
// launch: Grid-stride loop, each thread sorts one element

extern "C" __global__ void kernel_entry(unsigned int* input, unsigned int* output, int size) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int num_threads = blockDim.x;

    // Load data into shared memory
    extern __shared__ unsigned char shared_mem[];
    unsigned int temp = 0;
    if (tid < size) {
        temp = input[tid];
    }
    __syncthreads();

    // Sort in shared memory
    for (int shift = 0; shift < 32; shift += 8) {
        int mask = (1 << 8) - 1;
        unsigned char key = (temp >> shift) & mask;
        shared_mem[key] = temp;
        __syncthreads();
        if (tid < size) {
            input[tid] = shared_mem[key];
        }
        __syncthreads();
    }

    // Copy sorted data to output
    if (tid < size) {
        output[tid] = input[tid];
    }
}
