// task: Compute local entropy for each voxel in a 3D volume (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   data - input 3D volume of floats
// bounds: width, height, depth are positive integers
// launch: gridDim.x * blockDim.x = width, gridDim.y * blockDim.y = height, gridDim.z * blockDim.z = depth

__device__ float calculate_entropy(const float* data, long long idx, int width, int height, int depth) {
    float total = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            for (int k = -1; k <= 1; ++k) {
                long long neighbor_idx = idx + i * width + j * height + k;
                if (neighbor_idx >= 0 && neighbor_idx < width * height * depth) {
                    float value = data[neighbor_idx];
                    total += expf(-value);
                }
            }
        }
    }
    return -total * log2f(total / 27.0f); // Assuming a 3x3x3 neighborhood
}

extern "C" __global__ void kernel_entry(float* output, const float* data, int width, int height, int depth) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x + 
                    blockIdx.y * blockDim.y * width + 
                    blockIdx.z * blockDim.z * width * height;
    
    if (idx >= width * height * depth) return;

    float entropy = calculate_entropy(data, idx, width, height, depth);
    output[idx] = entropy;
}
