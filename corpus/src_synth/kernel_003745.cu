// task: PageRank for small graphs using shared memory for adjacency (float ranks)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   n - number of vertices, A - adjacency matrix, r - input/output rank vector
// bounds: 0 <= n <= 1024, A[i][j] is float, r[i] is float
// launch: gridDim.x * blockDim.x == n, blockDim.x <= 64

extern "C" __global__ void kernel_entry(int n, float* A, float* r) {
    extern __shared__ float s_r[];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < n) {
        s_r[tid] = r[i];
    }

    // Removed the sync
    if (i < n) {
        float sum = 0.0f;
        for (int j = 0; j < n; ++j) {
            if (A[j * n + i] != 0.0f) {
                sum += s_r[j];
            }
        }
        r[i] = sum / n;
    }
}
