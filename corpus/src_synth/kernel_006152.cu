// task: Sort particles by grid cell index using radix sort (int, global memory)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input_ptr - pointer to particle indices
// bounds: input_size is the number of particles
// launch: 1D block size of at least 256 threads, grid size determined by input_size
extern "C" __global__ void kernel_entry(int* input_ptr, int input_size) {
    extern __shared__ int shared_memory[];
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid < input_size) {
        shared_memory[tid] = input_ptr[gid];
    } else {
        shared_memory[tid] = -1; // Padding with a sentinel value
    }
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            int val = shared_memory[tid];
            int next_val = shared_memory[tid + s]; // Shifted by +1
            if (val > next_val) {
                shared_memory[tid] = next_val;
                shared_memory[tid + s] = val;
            }
        }
        __syncthreads();
    }

    if (gid < input_size) {
        input_ptr[gid] = shared_memory[tid];
    }
}
