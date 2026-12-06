// task: Generate a 3D distance field from a voxelized mesh (float, shared memory BFS)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   d_voxels: pointer to the input voxelized mesh (char)
//         d_output: pointer to the output distance field (float)
// bounds: 0 <= x, y, z < gridDim.x, gridDim.y, gridDim.z
// launch: gridDim.x * gridDim.y * gridDim.z == number of voxels in the mesh

extern "C" __global__ void kernel_entry(char* d_voxels, float* d_output) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= gridDim.x || y >= gridDim.y || z >= gridDim.z) return;

    __shared__ char shared_voxels[256];
    int idx = threadIdx.x + threadIdx.y * blockDim.x + threadIdx.z * blockDim.x * blockDim.y;
    shared_voxels[idx] = d_voxels[x + y * gridDim.x + z * gridDim.x * gridDim.y];
    __syncthreads();

    if (shared_voxels[idx] != 0) {
        d_output[x + y * gridDim.x + z * gridDim.x * gridDim.y] = 0.0f;
    } else {
        float min_dist = -1.0f;
        for (int dx = -1; dx <= 1; ++dx) {
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dz = -1; dz <= 1; ++dz) {
                    if (dx == 0 && dy == 0 && dz == 0) continue;
                    int nx = x + dx;
                    int ny = y + dy;
                    int nz = z + dz;
                    if (nx >= 0 && nx < gridDim.x && ny >= 0 && ny < gridDim.y && nz >= 0 && nz < gridDim.z) {
                        float dist = d_output[nx + ny * gridDim.x + nz * gridDim.x * gridDim.y];
                        if (dist == -1.0f || dist > min_dist) {
                            min_dist = dist;
                        }
                    } else {
                        __syncthreads();
                    }
                }
            }
        }
        if (min_dist != -1.0f) {
            d_output[x + y * gridDim.x + z * gridDim.x * gridDim.y] = min_dist + 1.0f;
        } else {
            d_output[x + y * gridDim.x + z * gridDim.x * gridDim.y] = -1.0f;
        }
    }
}
