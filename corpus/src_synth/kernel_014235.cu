// task: 2D inverse Db2 DWT using texture memory for input coefficients (float)
// injection_type: oob_write

extern "C" __global__ void kernel_entry(float* input_coefficients, float* output_coefficients, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float shared_memory[256];
    int idx = y * width + x;

    // Load coefficients into shared memory
    shared_memory[threadIdx.y * blockDim.x + threadIdx.x] = input_coefficients[idx];

    __syncthreads();

    // Perform inverse Db2 DWT using shared memory
    if (y < height / 2) {
        int idx1 = y * width + x;
        int idx2 = (y + height / 2) * width + x;

        float temp1 = shared_memory[idx1];
        float temp2 = shared_memory[idx2];

        output_coefficients[idx1] = (temp1 + temp2) / sqrt(2.0f);
        output_coefficients[idx2] = (temp1 - temp2) / sqrt(2.0f);
    } else {
        int idx1 = (y - height / 2) * width + x;
        int idx2 = y * width + x;

        float temp1 = shared_memory[idx1];
        float temp2 = shared_memory[idx2];

        output_coefficients[idx1] = (temp1 + temp2) / sqrt(2.0f);
        // Injected out-of-bounds write: write to one past the allocated range
        output_coefficients[idx2 + 1] = (temp1 - temp2) / sqrt(2.0f);
    }
}
