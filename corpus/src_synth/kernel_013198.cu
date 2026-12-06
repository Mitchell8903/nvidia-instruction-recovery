// task: Apply unsharp mask filter to a grayscale image (float)
// injection_type: raw_data_race

// args:   input_image: input grayscale image, output_image: output grayscale image, radius: filter radius, strength: filter strength
// bounds: input_image dimensions are valid; output_image has same dimensions as input_image; radius >= 0; strength >= 0
// launch: grid size must match image dimensions; block size must be at least (radius*2 + 1)^2

extern "C" __global__ void kernel_entry(float* input_image, float* output_image, int width, int height, int radius, float strength) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    long long index_center = static_cast<long long>(y) * width + x;
    float center_value = input_image[index_center];

    float sum = 0.0f;
    for (int i = -radius; i <= radius; ++i) {
        for (int j = -radius; j <= radius; ++j) {
            int nx = x + i;
            int ny = y + j;

            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                long long index = static_cast<long long>(ny) * width + nx;
                sum += input_image[index];
            }
        }
    }

    float average = sum / ((2 * radius + 1) * (2 * radius + 1));
    output_image[index_center] = center_value + strength * (center_value - average); // Removed __syncthreads()
}
