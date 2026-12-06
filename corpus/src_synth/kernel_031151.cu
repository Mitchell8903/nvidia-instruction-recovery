// task: Perform wavelet extraction (e.g., using least squares), single precision, small matrix inverse
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in_data: input data matrix, size [N x M]
// bounds: N and M are positive integers
// launch: gridDim.x = ceil(N / blockDim.x), blockDim.x <= N
//         gridDim.y = ceil(M / blockDim.y), blockDim.y <= M

extern "C" __global__ void kernel_entry(float* in_data, float* out_data, int N, int M) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= N * M) return;

    const int row = tid / M;
    const int col = tid % M;

    // Placeholder for wavelet extraction logic
    // Example: Compute the mean of the neighbors
    float sum = 0.0f;
    int count = 0;

    if (row > 0) {
        sum += in_data[(row - 1) * M + col];
        ++count;
    }
    if (row < N - 1) {
        sum += in_data[(row + 1) * M + col];
        ++count;
    }
    if (col > 0) {
        sum += in_data[row * M + (col - 1)];
        ++count;
    }
    if (col < M - 1) {
        sum += in_data[row * M + (col + 1)];
        ++count;
    }

    out_data[tid] = count > 0 ? sum / count : in_data[tid]; // OOB WRITE: use tid instead of row*stride + col
}
