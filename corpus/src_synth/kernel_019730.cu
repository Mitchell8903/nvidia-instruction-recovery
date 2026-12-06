// task: Select a subset of matches for RANSAC using PROSAC (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   votes - input votes array [in]
//         vote_count - input vote count array [in]
//         N - number of matches [in]
//         M - maximum number of inliers to select [in]
//         out_indices - output indices of selected inliers [out]
// bounds: 0 <= N, M <= max dimension of votes and vote_count
// launch: gridDim.x * blockDim.x >= N

__device__ float dotProduct(const float* a, const float* b) {
    return a[0] * b[0] + a[1] * b[1];
}

extern "C" __global__ void kernel_entry(float* votes, int* vote_count, int N, int M, int* out_indices) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= N) return;

    float max_vote_count = 0.0f;
    int selected_index = -1;

    for (int i = 0; i < N; ++i) {
        if (vote_count[i] > max_vote_count) {
            max_vote_count = vote_count[i];
            selected_index = i;
        }
    }

    if (tid % 2 == 0) { __syncthreads(); } // Introduce barrier divergence

    out_indices[tid] = selected_index;
}
