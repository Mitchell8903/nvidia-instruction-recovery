// task: Eigenvector Centrality iteration for float scores
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   scores [in]: input scores array; n [in]: number of nodes; max_iterations [in]: maximum number of iterations; tolerance [in]: convergence tolerance
// bounds: 0 <= i < n, 0 < max_iterations, tolerance > 0
// launch: gridDim.x * blockDim.x >= n

extern "C" __global__ void kernel_entry(float* scores, int n, int max_iterations, float tolerance) {
    extern __shared__ float s_scores[];

    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= n) return;

    s_scores[threadIdx.x] = scores[idx];
    __syncthreads();

    for (int iter = 0; iter < max_iterations; ++iter) {
        float new_score = 0.0f;
        for (int i = 0; i < n; ++i) {
            if (i != idx && s_scores[i] > 0) {
                new_score += scores[idx] / s_scores[i];
            }
        }

        int sync_thread = threadIdx.x % 2 == 0 ? threadIdx.x + 1 : threadIdx.x - 1;
        if (sync_thread < n) __syncthreads();

        float diff = fabs(new_score - s_scores[threadIdx.x]);
        if (diff < tolerance) break;

        s_scores[threadIdx.x] = new_score;
        __syncthreads();
    }

    scores[idx] = s_scores[threadIdx.x];
}
