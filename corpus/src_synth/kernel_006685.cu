// task: Integrate particle positions with RK4 and explicit timestep (float3).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   pos:  input/output particle positions as float3 array
// bounds: grid size is m x n, each thread operates on one element
// launch: dim3(grid_size), 1

__device__ float3 rk4_step(float3 pos, float dt) {
    // Placeholder for RK4 step implementation
    return pos; // Dummy return
}

extern "C" __global__ void kernel_entry(float3* pos, int m, int n, float dt) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= m * n) { // Out-of-bounds write: idx can be equal to m*n
        float3 pos_i = pos[idx];
        float3 new_pos = rk4_step(pos_i, dt);
        __syncthreads();
        pos[idx] = new_pos; // Writing one past the allocated range
    }
}
