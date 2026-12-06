// task: 2D inverse Haar DWT level 2 reconstruction (float, column-wise)
// injection_type: divergent_thread

// args:   input: Input data in row-major order, size [nRows * nCols]
// bounds: nRows is a power of 2; nCols is a multiple of 4
// launch: (nCols / 4) x (nRows / 2)

extern "C" __global__ void kernel_entry(float* input, float* output, int nRows, int nCols) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= nRows || col >= nCols) return;

    // Inverse Haar DWT Level 1
    __shared__ float s_data[32];
    s_data[threadIdx.y] = input[row * nCols + col];

    int sync_mask = 0;
    if (threadIdx.x < blockDim.x / 2) {
        sync_mask = __ballot_sync(0xFFFFFFFF, threadIdx.x < blockDim.x / 2);
        __syncthreads();
    }

    for (int i = 1; i < blockDim.x; i *= 2) {
        if (threadIdx.y >= i && threadIdx.y < blockDim.x) {
            int idx = threadIdx.y - i;
            s_data[threadIdx.y] += s_data[idx];
        }
        __syncthreads();
    }

    // Inverse Haar DWT Level 2
    float temp1 = s_data[0];
    float temp2 = s_data[16];
    s_data[0] = (temp1 + temp2) / sqrt(2.0f);
    s_data[16] = (temp1 - temp2) / sqrt(2.0f);

    __syncthreads();

    // Store the result
    output[row * nCols + col] = s_data[threadIdx.y];
}
