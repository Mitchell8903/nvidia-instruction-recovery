// task: Generate a batch of uniform floats into shared memory per block for subsequent processing.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   num_floats - number of floats to generate and store in shared memory
// bounds: num_floats must be positive and less than or equal to blockDim.x * blockDim.y * blockDim.z
// launch: grid-stride loop, one block per item

__device__ __forceinline__ float gen_uniform_float(int seed) {
    return (seed * 1103515245 + 12345) / 65536.0f;
}

extern "C" __global__ void kernel_entry(int num_floats, unsigned int seed, float* shared_mem_ptr) {
    extern __shared__ float shared_mem[];

    if (threadIdx.x >= blockDim.x * blockDim.y * blockDim.z || threadIdx.x >= num_floats) {
        return;
    }

    long long idx = static_cast<long long>(blockIdx.x * blockDim.x * blockDim.y * blockDim.z + threadIdx.x);
    int local_idx = threadIdx.x;

    // Initialize shared memory
    shared_mem[local_idx] = gen_uniform_float(seed ^ idx); // Remove if (threadIdx.x == 0)

    __syncthreads();

    // Copy data back to global memory if needed
    if (shared_mem_ptr) {
        shared_mem_ptr[idx] = shared_mem[local_idx];
    }
}
