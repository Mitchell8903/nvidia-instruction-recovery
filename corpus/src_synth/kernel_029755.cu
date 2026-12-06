// task: JFA storing both nearest and second nearest site coordinates (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x: input array of coordinates, y: output array to store nearest and second nearest sites
// bounds: x is a 2D array with dimensions (N, dim), y is a 3D array with dimensions (N, 2, dim)
// launch: at least N blocks, each block processes one element from x

__device__ float distance(float* p1, float* p2, int dim) {
    float d = 0;
    for (int i = 0; i < dim; ++i) {
        float diff = p1[i] - p2[i];
        d += diff * diff;
    }
    return sqrtf(d);
}

extern "C" __global__ void kernel_entry(float* x, float* y, int N, int dim) {
    long long idx = blockIdx.x;
    if (idx >= N) return;

    float* coord = &x[idx * dim];
    float minDist = INFINITY;
    float secondMinDist = INFINITY;
    float* nearestSite = nullptr;
    float* secondNearestSite = nullptr;

    for (int i = 0; i < N; ++i) {
        if (i == idx) continue;
        float* otherCoord = &x[i * dim];
        float dist = distance(coord, otherCoord, dim);
        if (dist < minDist) {
            secondMinDist = minDist;
            secondNearestSite = nearestSite;
            minDist = dist;
            nearestSite = otherCoord; // Removed __syncthreads() here
        } else if (dist < secondMinDist) {
            secondMinDist = dist;
            secondNearestSite = otherCoord;
        }
    }

    y[idx * 2 * dim] = nearestSite[0];
    y[idx * 2 * dim + 1] = nearestSite[1]; // Potential WAR race here
    y[idx * 2 * dim + dim] = secondNearestSite[0];
    y[idx * 2 * dim + dim + 1] = secondNearestSite[1];
}
