// task: Batched 8x8 2D DCT-II for 32x32 float images, processing in-place for both row and column transforms
// injection_type: oob_read

// args:   input: Pointer to the 32x32 float image data, output: Output buffer for DCT-II results
// bounds: None (assumed to be properly managed by the calling code)
// launch: The grid size and block size must allow for processing all 32x32 images without overwriting memory

extern "C" __global__ void kernel_entry(float* input, float* output) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= 32 || y >= 32) return;

    float sum = 0.0f;
    for (int k = 0; k < 8; ++k) {
        sum += input[(y * 32 + x) * 8 + k] * cos((2 * threadIdx.y + 1) * (k + 0.5) * M_PI / 16);
    }
    output[(y * 32 + x) * 8 + 0] = sum;

    __syncthreads();

    for (int k = 1; k < 8; ++k) {
        float sum = 0.0f;
        for (int i = 0; i < 8; ++i) {
            sum += input[(y * 32 + x) * 8 + i] * cos((2 * threadIdx.x + 1) * (i + 0.5) * M_PI / 16);
        }
        output[(y * 32 + x) * 8 + k] = sum;
    }

    // Injected OOB read vulnerability
    float oob_value = input[(y * 32 + x) * 8 + 8]; // Accessing index 8, which is out of bounds
}
