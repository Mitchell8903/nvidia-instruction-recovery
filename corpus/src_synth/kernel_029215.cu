// task: Extract points with minimum Z-coordinate within a local region (float3, shared memory for local min)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float3 find_local_min(float3 points[], int num_points) {
    __shared__ float3 shared_points[256];
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < num_points) {
        shared_points[tid] = points[idx];
    } else {
        shared_points[tid].x = 1.0e9f; // Initialize to a large value
        shared_points[tid].y = 1.0e9f;
        shared_points[tid].z = 1.0e9f;
    }

    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && shared_points[tid].z >= shared_points[tid + s].z) {
            shared_points[tid] = shared_points[tid + s];
        }
        __syncthreads();
    }

    return shared_points[0];
}

extern "C" __global__ void kernel_entry(float3 points[], float *min_z, int num_points) {
    int tid = threadIdx.x;
    if (tid < 1) {
        min_z[blockIdx.x] = find_local_min(points + blockIdx.x * blockDim.x, min(blockDim.x, num_points - blockIdx.x * blockDim.x)).z;
    }
}
