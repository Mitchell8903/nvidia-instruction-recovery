// task: Build a quantized Binned SAH BVH (int8, compressed nodes)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   grid_size (int): number of elements in the grid
// bounds: grid_size > 0, grid_size is a multiple of blockDim.x
// launch: [grid_size/blockDim.x] x 1

extern "C" __global__ void kernel_entry(const int* grid_data, int grid_size, int* bvh_nodes) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= grid_size) return;

    // WAW data race vulnerability
    bvh_nodes[idx] = threadIdx.x;  // Plain non-atomic write instead of atomicAdd/atomicExch/atomicCAS

}
