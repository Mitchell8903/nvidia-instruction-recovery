// task: Initialize 3D centroid accumulation buffers (float, zero out).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   centroids - 3D array to store centroid accumulations (float)
// bounds: gridDim.x * blockDim.x * blockDim.y * blockDim.z must be less than or equal to the number of elements in centroids
// launch: kernel should be launched with a grid size that covers all elements in centroids
extern "C" __global__ void kernel_entry(float* centroids, int width, int height, int depth) {
    long long idx = blockIdx.x * blockDim.x * blockDim.y * blockDim.z + threadIdx.x * blockDim.y * blockDim.z + threadIdx.y * blockDim.z + threadIdx.z;
    
    if (idx < width * height * depth) {
        // Remove __syncthreads() to introduce RAW race
        centroids[idx] = 0.0f;
        __syncthreads();
    }
}
