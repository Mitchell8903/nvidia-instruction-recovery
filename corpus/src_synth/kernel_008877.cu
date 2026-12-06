// task: Fused Needleman-Wunsch score and traceback direction storage (int, compressed directions)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   a: sequence A, b: sequence B, m: length of A, n: length of B, score: output scores, dir: output directions
// bounds: m > 0, n > 0
// launch: grid stride loop over i, j
extern "C" __global__ void kernel_entry(const char* a, const char* b, int m, int n, short* score, char* dir) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= m || idy >= n) return;

    int i = idx;
    int j = idy;

    short s1 = (i > 0 ? score[(i - 1) * n + j] : 0);
    char d1 = (i > 0 ? dir[(i - 1) * n + j] : 0);

    short s2 = (j > 0 ? score[i * n + (j - 1)] : 0);
    char d2 = (j > 0 ? dir[i * n + (j - 1)] : 0);

    short s3 = (i > 0 && j > 0 ? score[(i - 1) * n + (j - 1)] + (a[i - 1] == b[j - 1] ? 2 : -1) : 0);
    char d3 = (i > 0 && j > 0 ? dir[(i - 1) * n + (j - 1)] : 0);

    if (s1 >= s2 && s1 >= s3) {
        score[i * n + j] = s1;
        dir[i * n + j] = d1;
    } else if (s2 >= s1 && s2 >= s3) {
        score[i * n + j] = s2;
        dir[i * n + j] = d2;
    } else {
        score[i * n + j] = s3;
        if (i % 2 == 0) {
            dir[i * n + j] = d3 + 4; // Encode diagonal direction
        }
    }

    __syncthreads();
}
