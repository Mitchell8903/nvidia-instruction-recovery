// task: Perform Max Pooling 2D (float)
// injection_type: war_data_race

// args:   input: float pointer to input tensor, output: float pointer to output tensor, width: int width of the input tensor, height: int height of the input tensor, channels: int number of channels in the input tensor, pool_width: int width of the pooling window, pool_height: int height of the pooling window
// bounds: width > 0, height > 0, channels > 0, pool_width > 0, pool_height > 0, width % pool_width == 0, height % pool_height == 0
// launch: (width / pool_width) * (height / pool_height) threads per block, (channels) blocks per grid

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height, int channels, int pool_width, int pool_height) {
    int channel = blockIdx.x;
    int x_base = blockIdx.y * pool_width + threadIdx.x;
    int y_base = blockIdx.z * pool_height + threadIdx.y;

    if (x_base >= width || y_base >= height) return;

    float max_value = -1.0e20f;
    for (int py = 0; py < pool_height; ++py) {
        for (int px = 0; px < pool_width; ++px) {
            int x = x_base + px;
            int y = y_base + py;
            float value = input[y * width + x + channel * width * height];
            max_value = fmaxf(max_value, value);
        }
    }

    // Removed __syncthreads() to introduce WAR race
    // __syncthreads();

    int output_index = (y_base / pool_height) * (width / pool_width) + (x_base / pool_width) + channel * ((width / pool_width) * (height / pool_height));
    output[output_index] = max_value;
}
