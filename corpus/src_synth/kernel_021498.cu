// task: Update half precision dragonfly positions with shared memory for local group
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   old_pos: float2* - Pointer to the current positions of the dragons
// bounds: old_pos is at least (blockDim.x * blockDim.y) elements long
// launch: grid-stride loop over all dragonfly positions

__device__ __forceinline__ float2 add_float2(float2 a, float2 b) {
    return make_float2(a.x + b.x, a.y + b.y);
}

extern "C" __global__ void kernel_entry(float2* old_pos, float2* new_pos, const int num_dragonflies) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_dragonflies) return;

    // Initialize shared memory
    extern __shared__ float2 shared_mem[];
    const int shared_idx = threadIdx.x;
    shared_mem[shared_idx] = old_pos[idx];
    __syncthreads();

    // Perform local group update with shared memory
    for (int i = 1; i <= blockDim.x; ++i) {  // Change < to <=
        if (idx - i >= 0) {
            new_pos[idx] = add_float2(new_pos[idx], shared_mem[shared_idx - i]);  // Change [shared_idx - i] to [shared_idx - i + 1]
        }
    }

    __syncthreads();
}
