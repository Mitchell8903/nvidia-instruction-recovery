// task: 2D forward Bior2.6 DWT row-wise on float data (out-of-place)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input_ptr: pointer to input data, output_ptr: pointer to output data
// bounds: input_data is row-major with width % 2 == 0, height > 1
// launch: gridDim.x = (width / blockDim.x + 1) * height, blockDim.x = min(width, 256)

extern "C" __global__ void kernel_entry(float* input_ptr, float* output_ptr, int width, int height) {
    int row = blockIdx.y * blockDim.x + threadIdx.x;
    int col = blockIdx.x / (height / blockDim.x);
    
    if (row >= height || col >= width / 2) return;

    int index_low = row * width + 2 * col;
    int index_high = index_low + 1;

    float a0 = input_ptr[index_low];
    float a1 = input_ptr[index_low + 1];

    // Bior2.6 low-pass filter coefficients
    float cA2 = 0.1985f;
    float cD2 = -0.1731f;

    float low_pass = cA2 * a0 + cD2 * a1;
    float high_pass = cA2 * a1 + cD2 * a0;

    // Removed __syncthreads()
    output_ptr[index_low] = low_pass;
    output_ptr[index_high] = high_pass;
}
