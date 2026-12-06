// task: Calculate the perimeter of a 3D binary object (sum of boundary voxel faces)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input - pointer to the input volume (1 byte per voxel), dimX, dimY, dimZ - dimensions of the volume
// bounds: input is a 3D binary object with dimensions [dimX, dimY, dimZ], all dimensions are positive integers
// launch: grid stride loop, block size multiple of 8 in each dimension

extern "C" __global__ void kernel_entry(char* input, int dimX, int dimY, int dimZ) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long idy = blockIdx.y * blockDim.y + threadIdx.y;
    const long long idz = blockIdx.z * blockDim.z + threadIdx.z;

    if (idx >= dimX || idy >= dimY || idz >= dimZ) {
        return;
    }

    char voxel = input[idx * dimY * dimZ + idy * dimZ + idz];
    int count = 0;

    if (voxel == 1) {
        // Check all six faces
        if (idx > 0 && input[(idx - 1) * dimY * dimZ + idy * dimZ + idz] == 0) count++;
        if (idx < dimX - 1 && input[(idx + 1) * dimY * dimZ + idy * dimZ + idz] == 0) count++;
        if (idy > 0 && input[idx * dimY * dimZ + (idy - 1) * dimZ + idz] == 0) count++;
        if (idy < dimY - 1 && input[idx * dimY * dimZ + (idy + 1) * dimZ + idz] == 0) count++;
        if (idz > 0 && input[idx * dimY * dimZ + idy * dimZ + (idz - 1)] == 0) count++;
        if (idz < dimZ - 1 && input[idx * dimY * dimZ + idy * dimZ + (idz + 1)] == 0) count++;
    }

    __shared__ int shared_count[32][32][8];
    shared_count[threadIdx.x][threadIdx.y][threadIdx.z % 8] = count;

    // Reduce within block
    for (int s = blockDim.x / 2; s > 0; s /= 2) {
        if (threadIdx.x < s) {
            shared_count[threadIdx.x][threadIdx.y][threadIdx.z % 8] += shared_count[threadIdx.x + s][threadIdx.y][threadIdx.z % 8];
        }
        // __syncthreads(); // Removed to introduce WAR race
    }

    // Write result to global memory
    if (threadIdx.x == 0) {
        input[idx * dimY * dimZ + idy * dimZ + idz] = shared_count[0][0][threadIdx.z % 8];
    }
}
