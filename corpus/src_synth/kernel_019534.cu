// task: Traverse k-d tree for k-NN search (float, single query point per thread).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   q - query point coordinates, n - number of points, d - dimensionality, root - root node index
// bounds: q is a float array of length d, n and d are positive integers, root is non-negative integer less than n
// launch: 1D grid with size equal to n

__device__ float distance2(const float* p1, const float* p2, int d) {
    float sum = 0.0f;
    for (int i = 0; i < d; ++i) {
        float diff = p1[i] - p2[i];
        sum += diff * diff;
    }
    return sum;
}

extern "C" __global__ void kernel_entry(const float* q, const float* points, int n, int d, int root) {
    int idx = blockIdx.x + threadIdx.x;
    if (idx >= n) return;

    const float* p = &points[idx * d];
    float bestDist2 = distance2(q, p, d);
    int bestIdx = idx;

    __shared__ float sharedDist[32];
    // Injected WAW data race: plain non-atomic write instead of atomicAdd
    sharedDist[threadIdx.x] = bestDist2; 
    __syncthreads();

    for (int stride = 16; stride > 0; stride /= 2) {
        if (threadIdx.x < stride && threadIdx.x + stride < 32) {
            if (sharedDist[threadIdx.x] > sharedDist[threadIdx.x + stride]) {
                sharedDist[threadIdx.x] = sharedDist[threadIdx.x + stride];
            }
        }
        __syncthreads();
    }

    // Removed the if (threadIdx.x == 0) guard
    bestDist2 = sharedDist[0];
    for (int i = 1; i < n; ++i) {
        const float* p = &points[i * d];
        float dist2 = distance2(q, p, d);
        if (dist2 < bestDist2) {
            bestDist2 = dist2;
            bestIdx = i;
        }
    }

    __shared__ int sharedBestIdx[32];
    sharedBestIdx[threadIdx.x] = bestIdx;
    __syncthreads();

    for (int stride = 16; stride > 0; stride /= 2) {
        if (threadIdx.x < stride && threadIdx.x + stride < 32) {
            if (sharedDist[threadIdx.x] > sharedDist[threadIdx.x + stride]) {
                sharedBestIdx[threadIdx.x] = sharedBestIdx[threadIdx.x + stride];
            }
        }
        __syncthreads();
    }

    int bestGlobalIdx;
    if (threadIdx.x == 0) {
        bestGlobalIdx = sharedBestIdx[0];
    }
}
