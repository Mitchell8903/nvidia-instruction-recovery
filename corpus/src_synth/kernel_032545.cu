// task: Receptor pocket volume calculation (float, voxel sum)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float* voxels - input voxel data array
// bounds: voxels is a 3D array of dimensions x_size, y_size, z_size
// launch: gridDim.x * blockDim.x >= x_size
//         gridDim.y * blockDim.y >= y_size
//         gridDim.z * blockDim.z >= z_size

__device__ float voxel_sum(float* voxels, int x_size, int y_size, int z_size) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    float sum = 0.0f;

    if (x < x_size && y < y_size && z < z_size) {
        sum += voxels[z * y_size * x_size + y * x_size + x];
    }

    return sum;
}

extern "C" __global__ void kernel_entry(float* voxels, float* output, int x_size, int y_size, int z_size) {
    __shared__ float shared_sum[16];

    int idx = threadIdx.x;

    shared_sum[idx] = voxel_sum(voxels, x_size, y_size, z_size);

    // Removed the barrier
    // for (int s = blockDim.x / 2; s > 0; s /= 2) {
    if (idx < blockDim.x / 2) {
        shared_sum[idx] += shared_sum[idx + blockDim.x / 2];
    }
    // __syncthreads();
    // }

    if (idx == 0) {
        atomicAdd(output, shared_sum[0]);
    }
}
