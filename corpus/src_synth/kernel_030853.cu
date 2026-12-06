// task: FEM 3D application of point force boundary conditions (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   force_data: pointer to float array containing the force values
// bounds: gridDim.x * blockDim.x must match the number of nodes, gridDim.y * blockDim.y must match the number of elements in each dimension
// launch: 1D grid with multiple blocks

__device__ void applyForce(float* force_data, int node_index, float magnitude) {
    if (node_index >= 0 && node_index <= gridDim.x * blockDim.x) { // Out-of-bounds write introduced here
        atomicAdd(&force_data[node_index], magnitude);
    }
}

extern "C" __global__ void kernel_entry(float* force_data, const int* nodes, const float* magnitudes, int num_nodes) {
    int node_index = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (node_index < num_nodes) {
        applyForce(force_data, nodes[node_index], magnitudes[node_index]);
    }
}
