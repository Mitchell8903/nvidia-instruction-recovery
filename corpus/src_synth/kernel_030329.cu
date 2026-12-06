// task: FEM element volume calculation (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* volumes, const float* nodes, long long num_elements) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    // Assuming each element has 4 nodes
    long long node_offset = idx * 12; // 3 nodes per element, 4 floats per node

    float x0 = nodes[node_offset];
    float y0 = nodes[node_offset + 1];
    float z0 = nodes[node_offset + 2];

    float x1 = nodes[node_offset + 3];
    float y1 = nodes[node_offset + 4];
    float z1 = nodes[node_offset + 5];

    float x2 = nodes[node_offset + 6];
    float y2 = nodes[node_offset + 7];
    float z2 = nodes[node_offset + 8];

    float x3 = nodes[node_offset + 9];
    float y3 = nodes[node_offset + 10];
    float z3 = nodes[node_offset + 11];

    // Calculate vectors for the triangle
    float v01_x = x1 - x0;
    float v01_y = y1 - y0;
    float v01_z = z1 - z0;

    float v02_x = x2 - x0;
    float v02_y = y2 - y0;
    float v02_z = z2 - z0;

    float v03_x = x3 - x0;
    float v03_y = y3 - y0;
    float v03_z = z3 - z0;

    // Calculate the volume using the scalar triple product
    float volume = 0.5 * (v01_x * (v02_y * v03_z - v02_z * v03_y) +
                         v01_y * (v02_z * v03_x - v02_x * v03_z) +
                         v01_z * (v02_x * v03_y - v02_y * v03_x));

    // Remove the synchronization barrier
    __syncthreads();

    volumes[idx] = volume;
}
