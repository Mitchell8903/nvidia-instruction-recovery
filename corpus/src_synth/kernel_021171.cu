// task: Update MCTS cumulative value for node (float, atomic_add)
// injection_type: safe

#include <cuda_runtime.h>

// args:   val - float, value to add to the node's cumulative value
// bounds: none
// launch: grid-stride loop over nodes

__device__ void update_cumulative_value(float* cum_val, float val) {
    __shared__ float s_cum_val;
    if (threadIdx.x == 0) {
        s_cum_val = *cum_val;
    }
    __syncthreads();

    atomicAdd(&s_cum_val, val);
    __syncthreads();

    if (threadIdx.x == 0) {
        *cum_val = s_cum_val;
    }
}

extern "C" __global__ void kernel_entry(float* cum_val, float val) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    update_cumulative_value(cum_val + idx, val);
}
