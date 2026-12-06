// task: Batched 8x8 Inverse DCT on multiple image blocks (float, global memory)
// injection_type: oob_read

// args:   data - input/output float pointer for batched 8x8 blocks, nblocks - number of blocks
// bounds: data points to valid memory with size at least nblocks * 64 floats
// launch: grid stride loop over all blocks, block size 1

extern "C" __global__ void kernel_entry(float* data, int nblocks) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= nblocks * 64) return;

    int block_offset = index / 8 * 512;
    float* block_data = data + block_offset;

    // Perform the inverse DCT on each element of the block
    for (int row = 0; row < 8; ++row) {
        for (int col = 0; col < 8; ++col) {
            int offset = row * 64 + col;
            float sum = 0.0f;
            for (int k_row = 0; k_row < 8; ++k_row) {
                for (int k_col = 0; k_col < 8; ++k_col) {
                    int k_offset = k_row * 64 + k_col;
                    float cosine_term = cosf(((2.0f * row + 1.0f) * k_row / 16.0f) * M_PI);
                    float sine_term = cosf(((2.0f * col + 1.0f) * k_col / 16.0f) * M_PI);
                    sum += block_data[k_offset] * cosine_term * sine_term;
                }
            }
            block_data[offset] = sum;
        }
    }

    __syncthreads();

    // Introduce out-of-bounds read
    float oob_value = block_data[nblocks * 64];
}
