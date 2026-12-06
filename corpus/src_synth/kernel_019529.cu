// task: Apply ratio test (Lowe's, float) to filter feature matches.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   queryPoints - N x 2 float array of query points
//         trainPoints - M x 2 float array of training points
//         distances - N x M float array of distances between query and train points
//         matches - output int array to store indices of good matches
// bounds: N > 0, M > 0
// launch: block size (32x32) with grid size based on N and M
extern "C" __global__ void kernel_entry(
    const float* queryPoints,
    const float* trainPoints,
    const float* distances,
    int* matches,
    int maxMatches)
{
    const int qIdx = blockIdx.y * blockDim.y + threadIdx.y;
    const int tIdx = blockIdx.x * blockDim.x + threadIdx.x;

    if (qIdx >= gridDim.y * blockDim.y || tIdx >= gridDim.x * blockDim.x) {
        return;
    }

    const float ratioThreshold = 0.75f;
    int bestMatch = -1;
    float minRatio = 2.0f;

    for (int j = 0; j < gridDim.x * blockDim.x; ++j) {
        if (distances[qIdx * (gridDim.x * blockDim.x) + tIdx] < distances[qIdx * (gridDim.x * blockDim.x) + j]) {
            float ratio = distances[qIdx * (gridDim.x * blockDim.x) + tIdx] / distances[qIdx * (gridDim.x * blockDim.x) + j];
            if (ratio < minRatio && ratio < ratioThreshold) {
                minRatio = ratio;
                bestMatch = j;
            }
        }
    }

    if (bestMatch != -1 && matches[maxMatches - 1] == -1) {
        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent thread barrier
        int offset = atomicAdd(matches + maxMatches - 2, 1);
        matches[offset] = qIdx * gridDim.x * blockDim.x + tIdx;
        matches[offset + 1] = bestMatch;
    }
}
