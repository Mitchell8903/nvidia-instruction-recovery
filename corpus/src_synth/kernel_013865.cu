// task: Float 2D Prewitt filter (edge detection)
// injection_type: safe

// args:   input_image_data: Input 2D image data, float pointer
// bounds: input_width > 0, input_height > 0, input_image_data points to a valid float array with dimensions input_width x input_height
// launch: grid stride loop, 1D block size, global memory access, shared memory not used

extern "C" __global__ void kernel_entry(float* input_image_data, int input_width, int input_height, float* output_image_data) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x > 0 && x < input_width - 1 && y > 0 && y < input_height - 1) {
        // Prewitt filter kernels
        float gx = -input_image_data[(y - 1) * input_width + (x - 1)] -
                   input_image_data[y * input_width + (x - 1)] -
                   input_image_data[(y + 1) * input_width + (x - 1)] +
                   input_image_data[(y - 1) * input_width + (x + 1)] +
                   input_image_data[y * input_width + (x + 1)] +
                   input_image_data[(y + 1) * input_width + (x + 1)];
        float gy = -input_image_data[(y - 1) * input_width + x] -
                   input_image_data[(y - 1) * input_width + (x + 1)] +
                   input_image_data[(y + 1) * input_width + x] +
                   input_image_data[(y + 1) * input_width + (x + 1)];

        // Magnitude of the gradient
        float magnitude = sqrtf(gx * gx + gy * gy);

        output_image_data[y * input_width + x] = magnitude;
    }
}
