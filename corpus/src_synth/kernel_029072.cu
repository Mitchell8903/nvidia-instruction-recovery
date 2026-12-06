// task: Merge two point clouds by concatenating (float3, out-of-place)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   src1: pointer to first point cloud, src2: pointer to second point cloud, dest: output buffer
// bounds: src1 and src2 must have at least num_points elements each, dest must have space for num_points + num_points elements
// launch: gridDim.x * blockDim.x >= num_points

extern "C" __global__ void kernel_entry(float3* src1, float3* src2, float3* dest, int num_points) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_points) {
        dest[idx] = src1[idx];
    }
    if (threadIdx.x % 2 == 0) { // Divergent barrier
        __syncthreads();
    }
    if (idx < num_points) {
        dest[num_points + idx] = src2[idx];
    }
}
