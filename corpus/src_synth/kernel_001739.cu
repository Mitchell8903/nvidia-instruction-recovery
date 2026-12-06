// task: Fused QK^T matrix multiply and scaling for float32
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   a (input matrix), b (input matrix), c (output matrix), scale_factor (scalar to multiply by)
// bounds: a has dimensions [M, K], b has dimensions [K, N], c has dimensions [M, N]
// launch: grid is M x N, block size is 16 x 16

extern "C" __global__ void kernel_entry(const float* a, const float* b, float* c, float scale_factor) {
    const int M = gridDim.x;
    const int N = blockDim.y * gridDim.y;

    const int m = blockIdx.x;
    const int n = threadIdx.y + blockIdx.y * blockDim.y;

    if (m >= M || n >= N) return;

    float sum = 0.0f;
    for (int k = 0; k < 256; ++k) {
        __shared__ float As[16][16];
        __shared__ float Bs[16][16];

        const int a_idx = m * 256 + k;
        const int b_idx = k * 16 + n;

        if (a_idx < M * 256) As[threadIdx.x][threadIdx.y] = a[a_idx];
        else As[threadIdx.x][threadIdx.y] = 0.0f;

        if (b_idx < N * 16) Bs[threadIdx.x][threadIdx.y] = b[b_idx];
        else Bs[threadIdx.x][threadIdx.y] = 0.0f;

        __syncthreads(); // Remove this to introduce the race

        for (int i = 0; i < 16; ++i) {
            sum += As[i][threadIdx.y] * Bs[threadIdx.x][i];
        }

        __syncthreads();
    }

    c[m * N + n] = sum * scale_factor;
}
