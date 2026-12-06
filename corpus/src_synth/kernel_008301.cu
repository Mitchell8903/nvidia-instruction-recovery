// task: Custom 3x3 convolution with `float` kernel `float` out-of-place
// injection_type: war_data_race

// args:   input_ptr (input array), kernel_ptr (3x3 convolution kernel), output_ptr (output array)
// bounds: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height
// launch: 1D or 2D grid with at least one block per row/column of the input image

extern "C" __global__ void kernel_entry(float* input_ptr, float* kernel_ptr, float* output_ptr, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float sum = 0.0f;
        for (int ky = -1; ky <= 1; ++ky) {
            for (int kx = -1; kx <= 1; ++kx) {
                int idx_input = ((y + ky) * width + (x + kx));
                if (idx_input >= 0 && idx_input < width * height) {
                    sum += input_ptr[idx_input] * kernel_ptr[(ky + 1) * 3 + (kx + 1)];
                }
            }
        }
        output_ptr[y * width + x] = sum; // Removed __syncthreads() here
    }
}
