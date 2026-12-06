// task: Perform a 3D volume rendering with multiple scattering (float, single scattering contribution)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   volumeData - float pointer to the 3D volume data
//        gridDimX, gridDimY, gridDimZ - dimensions of the 3D volume
//        blockDimX, blockDimY, blockDimZ - block dimensions for the kernel
// bounds: 0 <= x < gridDimX, 0 <= y < gridDimY, 0 <= z < gridDimZ
// launch: Each thread processes one voxel in the volume

extern "C" __global__ void kernel_entry(float* volumeData, int gridDimX, int gridDimY, int gridDimZ) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= gridDimX || y >= gridDimY || z >= gridDimZ) {
        return;
    }

    // Initialize the output for this voxel
    float output = 0.0f;

    // Simulate multiple scattering contribution for this voxel
    // Here we assume a simple model where each voxel contributes equally to its neighbors
    if (x > 0 && y > 0 && z > 0) {
        output += volumeData[(z - 1) * gridDimY * gridDimX + (y - 1) * gridDimX + x];
    }
    if (x < gridDimX - 1 && y > 0 && z > 0) {
        output += volumeData[(z - 1) * gridDimY * gridDimX + (y - 1) * gridDimX + (x + 1)];
    }
    if (x > 0 && y < gridDimY - 1 && z > 0) {
        output += volumeData[(z - 1) * gridDimY * gridDimX + (y + 1) * gridDimX + x];
    }
    if (x < gridDimX - 1 && y < gridDimY - 1 && z > 0) {
        output += volumeData[(z - 1) * gridDimY * gridDimX + (y + 1) * gridDimX + (x + 1)];
    }

    // Write the result back to global memory
    __syncthreads(); // Remove this line to introduce a race condition
    volumeData[z * gridDimY * gridDimX + y * gridDimX + x] = output;
}
