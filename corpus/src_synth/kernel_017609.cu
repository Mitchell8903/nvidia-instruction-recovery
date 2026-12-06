// task: Batched conversion of N 4x4 HTMs to 16-element float arrays and transpose (float)
// injection_type: safe

// args:   htm_in: input HTM data, 4x4 floats per HTM
// bounds: htm_in is N x 4 x 4, N > 0
// launch: (N + 255) / 256

extern "C" __global__ void kernel_entry(float* htm_out, const float* htm_in, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            htm_out[4 * i + j] = htm_in[idx * 16 + 4 * j + i];
        }
    }
}
