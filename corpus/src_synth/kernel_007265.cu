// task: Compute vorticity magnitude (float, 3D)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   u: input velocity field in float[3]
// bounds: grid size is at least 3x3x3
// launch: one block per voxel

__device__ float vorticityMagnitude(float* u, int i, int j, int k, int width, int height) {
    float ux = u[(i + 1) % width * height * 3 + j * 3 + k] - u[(i - 1 + width) % width * height * 3 + j * 3 + k];
    float uy = u[i * height * 3 + (j + 1) % height * 3 + k] - u[i * height * 3 + (j - 1 + height) % height * 3 + k];
    float uz = u[i * height * 3 + j * 3 + (k + 1) % width * 3] - u[i * height * 3 + j * 3 + (k - 1 + width) % width * 3];

    return sqrtf(ux * uy + uy * uz + uz * ux);
}

extern "C" __global__ void kernel_entry(float* vorticity, float* u, int width, int height, int depth) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < width && y < height && z < depth) {
        vorticityMagnitude(u, x, y, z, width, height);  // Removed __syncthreads() barrier
        vorticity[x * height * depth + y * depth + z] = vorticityMagnitude(u, x, y, z, width, height);
    }
}
