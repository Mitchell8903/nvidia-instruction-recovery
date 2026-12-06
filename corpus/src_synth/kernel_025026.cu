// task: DBSCAN: Update point status (UNCLASSIFIED, CORE, BORDER, NOISE) based on neighbor analysis
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   points - input data points as floats, size N
//         labels - output labels for each point, size N
//         N - number of points
//         eps - neighborhood radius, float
//         minPoints - minimum number of points in a cluster, int
// bounds: N > 0, eps >= 0.0, minPoints > 1
// launch: grid stride loop over all points

__device__ bool withinEps(float x1, float y1, float x2, float y2, float eps) {
    return (x1 - x2) * (x1 - x2) + (y1 - y2) * (y1 - y2) <= eps * eps;
}

extern "C" __global__ void kernel_entry(float* points, int* labels, int N, float eps, int minPoints) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    const float x1 = points[idx * 2];
    const float y1 = points[idx * 2 + 1];

    int numNeighbors = 0;
    for (int i = 0; i < N; ++i) {
        if (i == idx) continue;
        const float x2 = points[i * 2];
        const float y2 = points[i * 2 + 1];
        if (withinEps(x1, y1, x2, y2, eps)) {
            numNeighbors++;
        }
    }

    if (numNeighbors >= minPoints) {
        labels[idx] = 0; // CORE
    } else {
        labels[idx] = -1; // NOISE
    }

    __syncthreads(); // Introduce barrier divergence
}
