// task: Check for global `float` system stability using a `grid_group` reduction on `float` state variables.
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* state_var, float* result) {
    __shared__ float s_state[256];

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    // Load global memory to shared memory with bounds check
    if (gid < gridDim.x * blockDim.x) {
        s_state[tid] = state_var[gid];
    } else {
        s_state[tid] = 0.0f;
    }

    __syncthreads();

    // Introduce barrier divergence: __syncthreads() inside a conditional block
    if (tid < 128) {  // Change this condition to introduce divergence
        __syncthreads();
    }

    // Reduce within the block using a simple grid-stride loop
    for (int s = blockDim.x / 2; s > 0; s /= 2) {
        if (tid < s) {
            s_state[tid] += s_state[tid + s];
        }
        __syncthreads();
    }

    // Write the block result to global memory if we are thread 0
    if (tid == 0) {
        atomicAdd(result, s_state[0]);
    }
}
