// task: Update per-vertex flags (uint) based on a global condition
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   cond_flag: uint - global condition to check
// bounds: gridDim.x * blockDim.x must be less than or equal to number of vertices
// launch: 1D grid with number of blocks = number of vertices / blockDim.x + 1 (rounded up)

extern "C" __global__ void kernel_entry(uint* flags, uint cond_flag) {
    int vertex_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (vertex_id < gridDim.x * blockDim.x) {
        if (flags[vertex_id] != cond_flag) {
            flags[vertex_id] = cond_flag;
        }
        __syncthreads(); // Ensure all writes are visible before exiting
    }
}
