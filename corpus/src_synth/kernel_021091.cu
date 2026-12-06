// task: Pad a 2D observation image with zeros (int8)
// injection_type: oob_write

// args:   input: input observation image, shape [H x W], int8
// bounds: H, W are positive integers; 0 <= padding <= min(H, W)/2
// launch: (H + 7) / 8 * (W + 7) / 8

extern "C" __global__ void kernel_entry(int8_t* input, int8_t* output, int H, int W, int padding) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= H || col >= W) return;

    const int padded_row = row + padding - 1; // Out-of-bounds write
    const int padded_col = col + padding;

    if (padded_row < 0 || padded_row >= H + 2 * padding || padded_col < 0 || padded_col >= W + 2 * padding) {
        output[row * (W + 2 * padding) + col] = 0;
    } else {
        output[row * (W + 2 * padding) + col] = input[row * W + col];
    }
}
