// task: Compute mean and variance of image patch (float)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float sumArray(float* data, int size) {
    float sum = 0.0f;
    for (int i = 0; i < size; ++i) {
        sum += data[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* input, float* output_mean, float* output_variance, int width, int height) {
    const int patch_size = 3;
    const int patch_area = patch_size * patch_size;
    
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    
    __shared__ float shared_patch[patch_area];
    
    if (row < height && col < width) {
        int offset = row * width + col;
        
        for (int i = 0; i < patch_size; ++i) {
            for (int j = 0; j < patch_size; ++j) {
                int patch_row = row + i - patch_size / 2;
                int patch_col = col + j - patch_size / 2;
                
                if (patch_row >= 0 && patch_row < height && patch_col >= 0 && patch_col < width) {
                    shared_patch[i * patch_size + j] = input[patch_row * width + patch_col];
                } else {
                    shared_patch[i * patch_size + j] = 0.0f;
                }
            }
        }
    }
    
    __syncthreads();
    
    float sum_patch = sumArray(shared_patch, patch_area);
    float mean_patch = sum_patch / patch_area;
    
    for (int i = 0; i < patch_area; ++i) {
        shared_patch[i] -= mean_patch;
    }
    
    float var_patch = sumArray(shared_patch, patch_area) / patch_area;
    
    if (row < height && col < width) {
        output_mean[row * width + col] = mean_patch;
        output_variance[row * width + col] = var_patch;
    }
}
