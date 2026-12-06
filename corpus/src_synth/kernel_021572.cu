// task: Calculate N-dimensional float Euclidean distance between two vectors
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x - input vector 1
//         y - input vector 2
//         dist - output distance
// bounds: x and y must have the same length N
// launch: (N+blockSize-1)/blockSize, blockSize

extern "C" __global__ void kernel_entry(float* x, float* y, float* dist) {
    const int N = 1; // Length of the vectors, to be set by host code
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx <= N) { // Vulnerability: out-of-bounds write due to <=
        float dx = x[idx] - y[idx];
        __shared__ float sharedDist;
        if (threadIdx.x == 0) {
            sharedDist = dx * dx;
        }
        __syncthreads();

        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (threadIdx.x < s) {
                sharedDist += __shfl_down_sync(0xFFFFFFFF, sharedDist, s);
            }
            __syncthreads();
        }

        if (threadIdx.x == 0) {
            dist[blockIdx.x] = sqrtf(sharedDist);
        }
    }
}
