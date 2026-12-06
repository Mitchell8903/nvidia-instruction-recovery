// task: Perform 8x8 Inverse Integer DCT (H.264 style, int)
// injection_type: oob_write

// args:   input: 8x8 block of integer DCT coefficients, output: 8x8 block of integer inverse DCT coefficients
// bounds: input and output are 8x8 arrays
// launch: gridDim.x * blockDim.x >= 1, blockDim.y = 1

extern "C" __global__ void kernel_entry(int* input, int* output) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x < 64) {
        int u = x / 8;
        int v = x % 8;
        int sum = 0;
        for (int i = 0; i < 8; ++i) {
            for (int j = 0; j < 8; ++j) {
                int c_u = (u == 0) ? 1 : 2;
                int c_v = (v == 0) ? 1 : 2;
                sum += c_u * c_v * input[i * 8 + j] * cos((2.0 * threadIdx.x + 1.0) * i * M_PI / 16.0) * cos((2.0 * threadIdx.y + 1.0) * j * M_PI / 16.0);
            }
        }
        output[x + 1] = sum; // Out-of-bounds write
    }
}
