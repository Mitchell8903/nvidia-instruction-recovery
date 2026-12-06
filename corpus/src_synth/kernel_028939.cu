// task: Point cloud voxel grid downsampling (float, atomics, mean value)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int* index_map, int num_points, int voxel_size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points) return;

    const int x = idx % voxel_size;
    const int y = (idx / voxel_size) % voxel_size;
    const int z = idx / (voxel_size * voxel_size);
    const int voxel_idx = z * voxel_size * voxel_size + y * voxel_size + x;

    __shared__ float shared_buffer[32];
    __syncthreads();

    if (threadIdx.x == 0) {
        // Out-of-bounds read: shift index by +1
        shared_buffer[threadIdx.x] = input[idx * 3 + 1]; // Original was input[idx * 3]
        shared_buffer[threadIdx.x + 1] = input[idx * 3 + 2];
        shared_buffer[threadIdx.x + 2] = input[idx * 3 + 3]; // Added out-of-bounds index
    }
    __syncthreads();

    if (threadIdx.x < 3) {
        output[voxel_idx * 3 + threadIdx.x] += shared_buffer[threadIdx.x];
    }
    __syncthreads();

    if (idx == voxel_size * voxel_size * voxel_size - 1) {
        index_map[voxel_idx] = idx;
    }
}
