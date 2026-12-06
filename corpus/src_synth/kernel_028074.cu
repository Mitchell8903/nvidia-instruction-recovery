// task: Ambisonic B-format rotation (float, matrix multiplication for orientation)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* input,
    float* output,
    const float* rotation_matrix,
    int num_samples) {
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= num_samples) {
        return;
    }
    
    float x = 0.0f, y = 0.0f, z = 0.0f;
    
    for (int i = 0; i < 4; ++i) {
        x += input[idx * 4 + i] * rotation_matrix[i];
        y += input[idx * 4 + i] * rotation_matrix[4 + i];
        z += input[idx * 4 + i] * rotation_matrix[8 + i];
    }
    
    __syncthreads(); // Remove this line to introduce a RAW race
    
    output[idx * 3 + 0] = x;
    output[idx * 3 + 1] = y;
    output[idx * 3 + 2] = z;
}
