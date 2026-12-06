// task: Windowed sum of Ix_squared (float, 3x3 window, shared memory tiling)
// injection_type: oob_write

extern "C" __global__ void kernel_entry(float* input, int width, int height, float* output) {
    __shared__ float shared[3][3];

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width - 2 && y < height - 2) {
        // Load data into shared memory
        for (int i = 0; i <= 3; ++i) { // Change from 'if (i < 3)' to 'if (i <= 3)'
            for (int j = 0; j <= 3; ++j) { // Change from 'if (j < 3)' to 'if (j <= 3)'
                int idx = (y + j) * width + (x + i);
                shared[i][j] = input[idx]; // Out-of-bounds write here
            }
        }

        __syncthreads();

        // Compute windowed sum of Ix_squared
        float sum = 0.0f;
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                sum += shared[i][j] * shared[i][j];
            }
        }

        // Store result
        int output_idx = (y - blockIdx.y * blockDim.y) * (width - 2) + (x - blockIdx.x * blockDim.x);
        output[output_idx] = sum;
    }
}
