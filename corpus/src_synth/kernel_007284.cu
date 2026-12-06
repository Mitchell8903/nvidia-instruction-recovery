// task: Perform cell tagging for adaptive grid based on curvature (int)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data: input float array representing the grid values
//         curvature: input float array representing the curvature at each point
//         tags: output int array where the tag of each cell will be stored
// bounds: 0 <= i < width, 0 <= j < height, 0 <= k < depth
// launch: width * height * depth threads

__device__ int getTag(float curvature) {
    if (curvature > 1.0f) return 2;
    else if (curvature > 0.5f) return 1;
    else return 0;
}

extern "C" __global__ void kernel_entry(
    const float* data, 
    const float* curvature, 
    int* tags, 
    int width, 
    int height, 
    int depth
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x +
                    blockIdx.y * blockDim.y * width * blockDim.x +
                    blockIdx.z * blockDim.z * width * height * blockDim.x;
    
    if (idx < static_cast<long long>(width) * height * depth) {
        int i = idx % width;
        int j = (idx / width) % height;
        int k = idx / (width * height);
        
        tags[idx] = getTag(curvature[idx]); // Removed __syncthreads() here
    }
}
