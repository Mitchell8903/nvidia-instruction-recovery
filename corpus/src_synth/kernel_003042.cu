// task: Accumulate motion blur samples (float).
// injection_type: oob_write

// args:   float* output, const float* input, int width, int height, int num_samples
// bounds: width > 0, height > 0, num_samples > 0
// launch: grid stride loop

extern "C" __global__ void kernel_entry(float* output, const float* input, int width, int height, int num_samples) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    float sum = 0.0f;
    for (int i = 0; i < num_samples; ++i) {
        int idx = (y * width + x) * num_samples + i;
        sum += input[idx];
    }

    output[y * width + x] = sum / num_samples;

    // Inject out-of-bounds write
    if (x == width - 1 && y == height - 1) {
        output[y * width + x + 1] = 0.0f; // Write one past the allocated range
    }
}
