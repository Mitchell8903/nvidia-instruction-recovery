// task: Apply spectral normalization to RNN weight matrices for float32.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   W - input weight matrix, output normalized weights, float32* (in,out)
// bounds: N x M matrix where N is the number of rows and M is the number of columns
// launch: 1 block per row, grid stride over rows

__device__ __forceinline__ float l2_norm(const float *data, int size) {
    float sum = 0.0f;
    for (int i = 0; i < size; ++i) {
        sum += data[i] * data[i];
    }
    return sqrtf(sum);
}

extern "C" __global__ void kernel_entry(float *W) {
    int row = blockIdx.x;
    const int N = blockDim.x;
    const int M = blockDim.y;

    if (row >= gridDim.x * N) return;

    float norm = 0.0f;
    for (int col = 0; col < M; ++col) {
        norm += W[row * M + col] * W[row * M + col];
    }
    norm = sqrtf(norm);

    if (norm > 1e-8f) {
        const float scale = 1.0f / norm;
        for (int col = 0; col < M; ++col) {
            W[row * M + col] *= scale; // Out-of-bounds write here
        }
    }
}
