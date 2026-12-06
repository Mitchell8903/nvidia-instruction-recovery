// task: 2D forward Db2 DWT row-wise on half data (out-of-place)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in: input array of size [N x M], out: output array of size [N x M/2], N: number of rows, M: number of columns (even)
// bounds: N > 0, M % 2 == 0
// launch: gridDim.x = (N + blockDim.x - 1) / blockDim.x, blockDim.x <= N, gridDim.y = (M / 2 + blockDim.y - 1) / blockDim.y, blockDim.y <= M/2

__device__ float db2_filter[4] = {0.25f, 0.75f, 0.75f, 0.25f};

__device__ __forceinline__ float filter(float a, float b, float c, float d) {
    return db2_filter[0] * a + db2_filter[1] * b + db2_filter[2] * c + db2_filter[3] * d;
}

extern "C" __global__ void kernel_entry(const float* in, float* out, int N, int M) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const int col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row >= N || col >= M / 2) return;

    const int even_col = col * 2;
    const int odd_col = even_col + 1;

    float low = filter(in[row * M + even_col - 1], in[row * M + even_col], in[row * M + odd_col], in[row * M + odd_col + 1]);
    float high = filter(in[row * M + even_col - 1] * 2, in[row * M + odd_col - 1] * 2, in[row * M + odd_col + 1] * 2, in[row * M + odd_col + 2] * 2) - low;

    out[row * M / 2 + col] = low;
    out[row * M / 2 + col + N * (M / 4)] = high; // OOB read here
}
