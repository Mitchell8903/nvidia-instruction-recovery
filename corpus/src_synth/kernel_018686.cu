// task: Apply Gaussian blur 3x3 to `float` image using shared memory
// injection_type: oob_read

// args:   in: input image, out: output image, width: image width, height: image height
// bounds: width and height must be multiples of 16
// launch: gridDim.x = (width + 15) / 16, blockDim.x = 16; gridDim.y = (height + 15) / 16, blockDim.y = 16

extern "C" __global__ void kernel_entry(float* in, float* out, int width, int height) {
    __shared__ float s_data[17 * 17];

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    // Bounds check
    if (x >= width || y >= height) return;

    // Load data into shared memory with padding
    int s_x = threadIdx.x + 8;
    int s_y = threadIdx.y + 8;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            if (x + i >= 0 && x + i < width && y + j >= 0 && y + j < height) {
                s_data[(s_y + j) * 17 + s_x + i] = in[(y + j) * width + (x + i)];
            } else {
                s_data[(s_y + j) * 17 + s_x + i] = 0.0f;
            }
        }
    }

    __syncthreads();

    // Apply Gaussian blur
    float sum = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            sum += s_data[(s_y + j) * 17 + s_x + i] * exp(-(i * i + j * j) / 2.0); // Injected oob_read here
        }
    }

    out[y * width + x] = sum;
}
