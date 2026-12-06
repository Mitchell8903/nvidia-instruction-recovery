// task: Perform parallel sorting of m/z-intensity pairs using Radix Sort (int, float bit-cast)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ __forceinline__ unsigned int bitExtract(unsigned int x, int offset) {
    return (x >> offset) & 0xFF;
}

extern "C" __global__ void kernel_entry(int* input_data, float* output_data, int m) {
    extern __shared__ unsigned int shared[];

    unsigned int tid = threadIdx.x;
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (gid < m) {
        shared[tid] = *reinterpret_cast<unsigned int*>(&input_data[gid]);
    }
    __syncthreads();

    // Sort in shared memory using bit-extraction for radix sort
    for (int offset = 0; offset < 32; offset += blockDim.x) {
        unsigned int key = shared[tid];
        if (tid + offset < m) {
            key |= bitExtract(shared[tid + offset], offset);
        }
        // Removed the second __syncthreads()
        // shared[tid] = key;
    }

    // Store sorted data back to global memory
    if (gid < m) {
        *reinterpret_cast<unsigned int*>(&output_data[gid]) = shared[tid];
    }
}
