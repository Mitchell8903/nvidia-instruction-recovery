// task: PageRank with explicit `double` precision for final ranks (double ranks)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   alpha - damping factor (float)
// bounds: N >= 1, out_degrees[i] > 0 for all i, inlinks[i][j] <= N-1, ranks[N] are uninitialized
// launch:<<<N, 1>>>(alpha, N, out_degrees, inlinks, ranks)

extern "C" __global__ void kernel_entry(float alpha, int N, const int* __restrict__ out_degrees, const int** __restrict__ inlinks, double* __restrict__ ranks) {
    int idx = blockIdx.x;
    if (idx >= N) return;

    double new_rank = (1.0 - alpha) / static_cast<double>(N);

    for (int j = 0; j < out_degrees[idx]; ++j) {
        int inlink_idx = inlinks[idx][j];
        __syncthreads(); // Introducing divergence
        if (idx % 2 == 0) {
            ranks[inlink_idx] += alpha * ranks[idx] / static_cast<double>(out_degrees[idx]);
        }
        __syncthreads();
    }
}
