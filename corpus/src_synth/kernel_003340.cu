// task: Clear specific voxel regions in a sparse voxel grid (int, bit manipulation)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   data - pointer to the voxel grid
// bounds: grid size is fixed at 1024x1024x1024
// launch: 1024x1024x1 block, 1024x1024x1 grid

extern "C" __global__ void kernel_entry(int* data) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;
    const long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < 1024 && y < 1024 && z < 1024) {
        const long long index = x + y * 1024 + z * 1024 * 1024;
        if (threadIdx.x % 2 == 0) { // Thread divergence at barrier
            __syncthreads();
        }
        data[index] &= ~(1 << 3); // Clear the 4th bit
    }
}
