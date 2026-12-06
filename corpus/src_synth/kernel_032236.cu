// task: Find k-shortest paths for alternatives (float, Yen's algorithm step).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   dists - input distance matrix, k - number of paths to find
// bounds: dists is a square matrix with dimensions N x N where N > 0
// launch: grid-stride loop over rows of the distance matrix

__device__ float minDistance(float* dists, int size, int index) {
    float minDist = __FLT_MAX__;
    for (int i = 0; i < size; ++i) {
        if (i != index && dists[index * size + i] < minDist) {
            minDist = dists[index * size + i];
        }
    }
    return minDist;
}

__device__ int argminDistance(float* dists, int size, int index) {
    float minDist = __FLT_MAX__;
    int minIndex = -1;
    for (int i = 0; i < size; ++i) {
        if (i != index && dists[index * size + i] < minDist) {
            minDist = dists[index * size + i];
            minIndex = i;
        }
    }
    return minIndex;
}

extern "C" __global__ void kernel_entry(float* dists, float* result, int N, int k) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= N) {
        return;
    }

    for (int i = 1; i <= k; ++i) {
        int u = argminDistance(dists, N, row);
        dists[row * N + u] = __FLT_MAX__; // Swap this line with the next one
        result[row * k + i - 1] = dists[row * N + u];
    }
}
