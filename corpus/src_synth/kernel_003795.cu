// task: PageRank for personalized recommendations (float recommendations)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   n          - number of nodes
//        outdeg     - array of out-degrees for each node
//        adjMatrix  - adjacency matrix in row-major order
//        scores     - input page ranks, output recommendations
// bounds: 0 <= i < n for all indices
// launch: (n + blockDim.x - 1) / blockDim.x threads per block

__device__ float clamp(float value, float minVal, float maxVal) {
    return max(min(value, maxVal), minVal);
}

extern "C" __global__ void kernel_entry(
    int n,
    const int* outdeg,
    const float* adjMatrix,
    float* scores
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float newScore = 0.0f;
    for (int j = 0; j < n; ++j) {
        if (adjMatrix[idx * n + j] == 1 && threadIdx.x % 2 == 0) { // Introduce divergence here
            newScore += scores[j] / outdeg[j];
        }
    }

    scores[idx] = clamp(newScore, 0.0f, 1.0f);
}
