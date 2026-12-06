// task: Calculate pairwise distances squared (float, shared memory, tiled).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x - input array of float vectors, n - number of vectors, d - dimension of vectors
// bounds: n > 0, d > 0, valid pointers to x and output buffer
// launch: min(gridSize.x) * blockDim.x >= n

__device__ float distSquared(float* a, float* b, int d) {
    float sum = 0.0f;
    for (int i = 0; i < d; ++i) {
        float diff = a[i] - b[i];
        sum += diff * diff;
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* x, int* output, int n, int d) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    extern __shared__ float shared[];
    float localDist = 0.0f;

    for (int j = 0; j < n; ++j) {
        float* a = x + j * d;
        float* b = x + idx * d;
        localDist += distSquared(a, b, d);
    }

    shared[threadIdx.x] = localDist;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            shared[threadIdx.x] += shared[threadIdx.x + stride];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        output[idx + 1] = static_cast<int>(shared[0]); // Out-of-bounds write
    }
}
