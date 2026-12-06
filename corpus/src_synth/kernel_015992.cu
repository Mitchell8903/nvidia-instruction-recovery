// task: Initialize 2D topography field from constant memory array (float).
// injection_type: safe

#include <cuda_runtime.h>

// args:   float* topo_field - pointer to the 2D topography field
// bounds: topo_width and topo_height are positive integers
// launch: gridDim.x * blockDim.x >= topo_width, gridDim.y * blockDim.y >= topo_height

__constant__ float const_topo[1024]; // Assuming maximum size of 1024 elements for simplicity

extern "C" __global__ void kernel_entry(float* topo_field, int topo_width, int topo_height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    // Bounds check
    if (x >= topo_width || y >= topo_height) return;

    // Initialize topography field from constant memory array
    int idx = y * topo_width + x;
    topo_field[idx] = const_topo[idx % 1024]; // Wrap around the constant array if needed
}
