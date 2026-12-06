// task: Global kurtosis for float column (requiring moments calculation).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A: input array, N: size of array
// bounds: A is a valid pointer to at least N elements
// launch: grid stride loop over A with block size 256

__device__ float moments(float x1, float x2) {
    return (x1 * x2);
}

extern "C" __global__ void kernel_entry(const float* A, int N, float* out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float mean = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f, n = 1.0f;

    __shared__ float shared[256];
    shared[threadIdx.x] = A[idx];
    __syncthreads();

    for (int i = 0; i < blockDim.x; ++i) {
        mean += shared[i];
    }
    mean /= blockDim.x;
    if (threadIdx.x < 128) {  // Introduce barrier divergence
        __syncthreads();
    }

    for (int i = 0; i < blockDim.x; ++i) {
        sum1 += moments(shared[i] - mean, 1.0f);
        sum2 += moments(shared[i] - mean, 2.0f);
        sum3 += moments(shared[i] - mean, 4.0f);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        out[blockIdx.x] = sum3 / (n * n * n) - 3.0f * sum1 * sum2 / (n * n) + 6.0f * sum1 * sum1 * sum1 / n;
    }
}
