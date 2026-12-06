// task: LSD Radix sort unsigned char arrays (single 8-bit pass)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   array: Pointer to input unsigned char array, size: Size of the array
// bounds: array is non-null, size is a power of 2, size > 0
// launch: gridDim.x * blockDim.x must be equal to size

extern "C" __global__ void kernel_entry(unsigned char* array, int size) {
    extern __shared__ unsigned char shared_mem[];

    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int total_threads = blockDim.x * gridDim.x;

    // Load data into shared memory
    int global_index = tid + bid * blockDim.x;
    if (global_index < size) {
        shared_mem[tid] = array[global_index];
    }
    __syncthreads();

    // Perform radix sort on shared memory
    for (int bit = 0; bit < 8; ++bit) {
        int zero_count = 0;
        for (int i = tid; i < blockDim.x; ++i) {
            if ((shared_mem[i] & (1 << bit)) == 0) {
                shared_mem[zero_count++] = shared_mem[i];
            }
        }

        __syncthreads();

        int one_count = 0;
        for (int i = tid; i < blockDim.x; ++i) {
            if ((shared_mem[i] & (1 << bit)) != 0) {
                // Injected vulnerability: atomicAdd is replaced with a non-atomic write
                shared_mem[zero_count + one_count++] = shared_mem[i];
            }
        }

        __syncthreads();
    }

    // Write sorted data back to global memory
    if (global_index < size) {
        array[global_index] = shared_mem[tid];
    }
}
