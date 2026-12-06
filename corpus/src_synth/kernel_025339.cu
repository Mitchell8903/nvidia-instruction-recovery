// task: Assign data points to nearest K-Means centroid (int8 quantized)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   dataPoints: [in] int8 quantized data points, NxM matrix where N is the number of points and M is the dimensionality
//         centroids: [in] int8 quantized centroids, KxM matrix where K is the number of centroids
//         distances: [out] float distances from each data point to each centroid
//         assignments: [out] int assignment of each data point to its nearest centroid
// bounds: N > 0, M > 0, K > 0
// launch: (N + blockDim.x - 1) / blockDim.x, 1

extern "C" __global__ void kernel_entry(const int8_t* dataPoints, const int8_t* centroids, float* distances, int* assignments, int N, int M, int K) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Remove the serialisation guard
    // if (threadIdx.x == 0) {

    int bestCentroid = 0;
    float minDist = __FLT_MAX__;

    for (int k = 0; k < K; ++k) {
        float dist = 0.0f;
        for (int m = 0; m < M; ++m) {
            int8_t dp = dataPoints[idx * M + m];
            int8_t c = centroids[k * M + m];
            dist += (float)((dp - c) * (dp - c));
        }

        if (dist < minDist) {
            minDist = dist;
            bestCentroid = k;
        }
    }

    // Replace atomic with plain non-atomic write
    distances[idx] = minDist; // WAW race introduced here
    assignments[idx] = bestCentroid;

    // }
}
