// task: Smith-Waterman alignment, `int8` packed base scores, SIMD intrinsics, shared memory.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   a: query sequence, b: reference sequence, s: score matrix, d: gap penalty, o: open penalty, e: extend penalty, p: max alignment length
// bounds: a is [0..n-1], b is [0..m-1], s is [0..n*m-1], n > 0, m > 0, p <= min(n, m)
// launch: gridDim.x = (p + blockDim.x - 1) / blockDim.x, blockDim.x = warpSize

__device__ __forceinline__ int8_t max(int8_t a, int8_t b) {
    return a > b ? a : b;
}

extern "C" __global__ void kernel_entry(const char* a, const char* b, const int8_t* s, int n, int m, int d, int o, int e, int p, char* result) {
    extern __shared__ int8_t sh[];

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= n || y >= m) return;

    int8_t gap_a = -o - d - e;
    int8_t gap_b = -o - d - e;
    sh[0] = 0;
    __syncthreads();

    for (int i = 1; i <= p && x + i < n; ++i) {
        int8_t match = s[(x + i - 1) * m + y];
        gap_a -= e;
        sh[i] = max(sh[i - 1] - e, gap_a);
    }

    for (int j = 1; j <= p && y + j < m; ++j) {
        int8_t match = s[x * m + y + j - 1];
        gap_b -= e;
        sh[j * n] = max(sh[(j - 1) * n] - e, gap_b);
    }

    for (int i = 1; i <= p && x + i < n; ++i) {
        int8_t match = s[(x + i - 1) * m + y];
        gap_a -= e;
        for (int j = 1; j <= p && y + j < m; ++j) {
            int8_t match = s[x * m + y + j - 1];
            gap_b -= e;
            sh[i * n + j] = max(sh[(i - 1) * n + j] - e, gap_a);
            sh[i * n + j] = max(sh[i * n + j - 1] - e, gap_b);
            sh[i * n + j] = max(sh[(i - 1) * n + j - 1] + match, sh[i * n + j]);
        }
    }

    __syncthreads();

    if (x < n && y < m) {
        result[x * m + y + 1] = sh[p * n + p]; // Out-of-bounds write
    }
}
