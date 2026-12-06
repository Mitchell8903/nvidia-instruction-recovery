// task: Calculate 8D integral with Sobol sequence generation, 2048 samples per thread, and cooperative group double reduction, with global direction vectors loaded from file.
// injection_type: safe

#include <cuda_runtime.h>

// args:   d_directions[3*8]: Global direction vectors for 8 dimensions (3 floats per dimension)
// bounds: None, assumes valid direction vectors and grid/block sizes.
// launch: min(256, blockDim.x) threads per block, 1D grid.

__device__ float dotProduct(const float* a, const float* b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

extern "C" __global__ void kernel_entry(float* output, const float* d_directions) {
    int sample = blockIdx.x * blockDim.x + threadIdx.x;
    float sum = 0.0f;

    for (int i = 0; i < 2048; ++i) {
        long long idx = sample * 8 + i;
        __shared__ float shared[3];
        if (threadIdx.x < 8) {
            shared[threadIdx.x] = d_directions[idx];
        }
        __syncthreads();

        float x = threadIdx.x % 2 == 0 ? 1.0f : -1.0f;
        for (int j = 0; j < 3; ++j) {
            sum += dotProduct(&shared[j], &shared[j]);
        }
    }

    __shared__ float sh[32];
    int tid = threadIdx.x % warpSize;
    sh[tid] = sum;
    __syncthreads();

    for (int s = warpSize / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sh[tid] += sh[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        output[blockIdx.x * blockDim.x + threadIdx.x] = sh[0];
    }
}
