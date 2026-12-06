// task: Binarize 16x16 float difference matrix based on the difference from the mean of its neighbors for dHash
// injection_type: oob_write

extern "C" __global__ void kernel_entry(float *diffMatrix) {
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;
    const int idy = threadIdx.y + blockIdx.y * blockDim.y;

    if (idx >= 4 || idy >= 4) return;

    float mean = 0.0f;
    for (int i = idx - 1; i <= idx + 1; ++i) {
        for (int j = idy - 1; j <= idy + 1; ++j) {
            if (i >= 0 && i < 4 && j >= 0 && j < 4) {
                mean += diffMatrix[(j * 4 + i)];
            }
        }
    }
    mean /= 9.0f;

    for (int i = idx - 1; i <= idx + 2; ++i) { // Shifted write index by +1
        for (int j = idy - 1; j <= idy + 1; ++j) {
            if (i >= 0 && i < 4 && j >= 0 && j < 4) {
                diffMatrix[(j * 4 + i)] = (diffMatrix[(j * 4 + i)] > mean) ? 1.0f : -1.0f;
            }
        }
    }

    __syncthreads();
}
