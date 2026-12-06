// task: Hierarchical: Find the minimum distance and corresponding indices in a row of distance matrix
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   dists - input distance matrix; N - number of rows, M - number of columns
// bounds: N > 0, M > 0
// launch: grid size (N/16 + 1) x (M/16 + 1), block size 16x16

extern "C" __global__ void kernel_entry(float* dists, int N, int M) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= N || col >= M) return;

    float minDist = dists[row * M + col];
    int minIndex = col;

    __shared__ float sharedMinDist[16][16];
    __shared__ int sharedMinIndex[16][16];

    sharedMinDist[threadIdx.y][threadIdx.x] = dists[row * M + col];
    sharedMinIndex[threadIdx.y][threadIdx.x] = col;

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            float l = sharedMinDist[threadIdx.y][threadIdx.x];
            int li = sharedMinIndex[threadIdx.y][threadIdx.x];
            float r = sharedMinDist[threadIdx.y][threadIdx.x + s];
            int ri = sharedMinIndex[threadIdx.y][threadIdx.x + s];

            if (r < l) {
                sharedMinDist[threadIdx.y][threadIdx.x] = r;
                sharedMinIndex[threadIdx.y][threadIdx.x] = ri;
            }
        }
    }

    for (int s = blockDim.y / 2; s > 0; s >>= 1) {
        if (threadIdx.y < s) {
            float l = sharedMinDist[threadIdx.y][threadIdx.x];
            int li = sharedMinIndex[threadIdx.y][threadIdx.x];
            float r = sharedMinDist[threadIdx.y + s][threadIdx.x];
            int ri = sharedMinIndex[threadIdx.y + s][threadIdx.x];

            if (r < l) {
                sharedMinDist[threadIdx.y][threadIdx.x] = r;
                sharedMinIndex[threadIdx.y][threadIdx.x] = ri;
            }
        }
    }

    __syncthreads();

    minDist = sharedMinDist[0][0];
    minIndex = sharedMinIndex[0][0];

    if (threadIdx.x == 0 && threadIdx.y == 0) {
        dists[row * M + col] = minDist;
    }
}
