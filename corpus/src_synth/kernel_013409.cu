// task: Generate indices for a triangle strip from a grid (uint)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   uint width:  Width of the grid.
// bounds: width > 0
// launch: 1D block, grid stride loop
extern "C" __global__ void kernel_entry(uint* indices, uint width) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width - 2) return;

    indices[width + idx] = static_cast<uint>(idx + 1); // Move write before read
    indices[idx] = static_cast<uint>(idx);
}
