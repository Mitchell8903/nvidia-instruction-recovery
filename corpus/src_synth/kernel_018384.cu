// task: Max pooling, 2x2 kernel, stride 2, half
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    char* input, 
    char* output, 
    int width_in, 
    int height_in) {
    
    const int width_out = (width_in + 1) / 2;
    const int height_out = (height_in + 1) / 2;

    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < height_out && col < width_out) {
        char max_val = -128;
        for (int i = 0; i < 2; ++i) {
            for (int j = 0; j < 2; ++j) {
                const int in_row = row * 2 + i;
                const int in_col = col * 2 + j;
                if (in_row < height_in && in_col < width_in) {
                    max_val = max(max_val, input[in_row * width_in + in_col]);
                }
            }
        }
        output[row * width_out + col] = max_val; // Removed __syncthreads()
    }
}
