// task: K-Means: Apply a soft assignment (probabilistic) to K-Means clusters for float points
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   dataPoints - pointer to input data points, N points of D dimensions
//        centroids - pointer to cluster centroids, K points of D dimensions
//        distances - pointer to output distances for each point to each centroid
// bounds: N >= 1, D >= 1, K >= 1
// launch: N * Bx threads per block

extern "C" __global__ void kernel_entry(float* dataPoints, float* centroids, float* distances) {
    const int N = gridDim.x * blockDim.x;
    const int D = blockDim.y;
    const int K = gridDim.z;

    const int pointIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (pointIdx >= N) return;

    const float* point = dataPoints + pointIdx * D;
    float* distPoint = distances + pointIdx * K;

    // Initialize distances to a large value
    for (int k = 0; k < K; ++k) {
        distPoint[k] = __FLT_MAX__;
    }

    const int centroidStart = blockIdx.z * blockDim.y * blockDim.x;
    for (int d = 0; d < D; ++d) {
        float sum = 0.0f;
        for (int k = centroidStart + threadIdx.x; k < K * D; k += blockDim.x) {
            int centroidIdx = k / D;
            int dimIdx = k % D;

            float diff = point[d] - centroids[centroidIdx * D + dimIdx];
            sum += diff * diff;
        }

        for (int k = 0; k < K; ++k) { // Removed __syncthreads() here
            distPoint[k] = fminf(distPoint[k], sum);
        }
    }
}
