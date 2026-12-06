// task: Reconstruct higher-order cell values using unstructured grid neighbors (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input_data: input float data on the grid
//         output_data: output float data to be reconstructed
//         grid_size: size of the 3D grid (x, y, z)
//         neighbor_count: number of neighbors to use for reconstruction
// bounds: grid_size > 0, neighbor_count > 0
// launch: 1 block with 1 thread

extern "C" __global__ void kernel_entry(const float* input_data, float* output_data, int3 grid_size, int neighbor_count) {
    int x = blockIdx.x * blockDim.x;
    int y = blockIdx.y * blockDim.y;
    int z = blockIdx.z * blockDim.z;

    if (x >= grid_size.x || y >= grid_size.y || z >= grid_size.z) return;

    float sum = 0.0f;
    int count = 0;

    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dz = -1; dz <= 1; ++dz) {
                if (dx == 0 && dy == 0 && dz == 0) continue;

                int nx = x + dx;
                int ny = y + dy;
                int nz = z + dz;

                if (nx >= 0 && nx < grid_size.x && ny >= 0 && ny < grid_size.y && nz >= 0 && nz < grid_size.z) {
                    sum += input_data[nz * grid_size.x * grid_size.y + ny * grid_size.x + nx];
                    ++count;
                }
            }
        }
    }

    if (count > 0) {
        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier
        output_data[z * grid_size.x * grid_size.y + y * grid_size.x + x] = sum / count;
    } else {
        output_data[z * grid_size.x * grid_size.y + y * grid_size.x + x] = input_data[z * grid_size.x * grid_size.y + y * grid_size.x + x];
    }
}
