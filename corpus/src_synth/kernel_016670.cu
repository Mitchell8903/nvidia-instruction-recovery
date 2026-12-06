// task: Update `int` counter for `int8_t` resource allocations using `atomic_add` on an array indexed by resource type.
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ int resource_counter[256] = {0};

__device__ inline void update_resource_counter(int type, int amount) {
    atomicAdd(&resource_counter[type], amount);
}

extern "C" __global__ void kernel_entry(const char* allocations, int num_allocations, const short* types) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_allocations) {
        update_resource_counter(types[idx], 1); // Removed __syncthreads()
    }
}
