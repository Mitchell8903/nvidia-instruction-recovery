// task: Refine mask edges using gradient information (e.g., thinning based on magnitude)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input_mask - input binary mask, output_mask - output binary mask, width - width of the image, height - height of the image, step_size - size of the gradient step
// bounds: width and height must be greater than 1
// launch: grid stride loop with full blocks

__device__ float calculateGradientMagnitude(char* input_mask, int width, int height, int x, int y) {
    float magnitude = 0.0f;
    int offsets[4][2] = { {-1, 0}, {1, 0}, {0, -1}, {0, 1} };
    
    for (int i = 0; i < 4; ++i) {
        int nx = x + offsets[i][0];
        int ny = y + offsets[i][1];
        
        if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
            magnitude += input_mask[ny * width + nx] != input_mask[y * width + x] ? 1.0f : 0.0f;
        }
    }
    
    return magnitude;
}

extern "C" __global__ void kernel_entry(char* input_mask, char* output_mask, int width, int height, float step_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (idx >= width || idy >= height) return;
    
    __syncthreads(); // Add a synchronization barrier here
    
    float gradient_magnitude = calculateGradientMagnitude(input_mask, width, height, idx, idy);
    
    output_mask[idy * width + idx] = input_mask[idy * width + idx] ? (gradient_magnitude < step_size ? 0 : 1) : 0;
}
