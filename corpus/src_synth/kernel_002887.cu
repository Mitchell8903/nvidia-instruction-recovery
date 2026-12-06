// task: Coalesce ray data reads from global memory into shared memory for warp processing (float4 ray_data, shared memory).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   ray_data: pointer to global array of float4 ray data
// bounds: grid.x * blockDim.x must be at least the number of rays
// launch: 1D grid, 32 or more threads per block

__device__ void readRayData(float4* ray_data, float4 shared_ray_data[32]) {
    int tid = threadIdx.x;
    long long global_index = (long long)blockIdx.x * blockDim.x + tid;
    if (global_index < gridDim.x * blockDim.x) {
        shared_ray_data[tid] = ray_data[global_index];
    }
}

extern "C" __global__ void kernel_entry(float4* ray_data, float4* output) {
    int tid = threadIdx.x;
    float4 shared_ray_data[32];

    // Read ray data into shared memory
    readRayData(ray_data, shared_ray_data);

    // Synchronize to ensure all reads are complete
    __syncthreads();

    // Process the ray data in shared memory (example: store it back)
    output[tid] = tid == 0 ? shared_ray_data[0] : shared_ray_data[tid];
}
