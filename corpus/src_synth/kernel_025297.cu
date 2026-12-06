// task: General: Compute sum of absolute differences (SAD) for float feature vectors
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - input feature vector 1, B - input feature vector 2, N - number of elements
// bounds: A and B must be at least N floats long
// launch: grid-stride loop with block size 256

__device__ float sad(float a, float b) {
    return fabsf(a - b);
}

extern "C" __global__ void kernel_entry(const float* A, const float* B, int N, float* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float sum = 0.0f;
    for (long long i = idx; i < N; i += gridDim.x * blockDim.x) {
        sum += sad(A[i], B[i]);
    }
    __shared__ float shared_sum[256];
    shared_sum[threadIdx.x] = sum;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_sum[threadIdx.x] += shared_sum[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(result, shared_sum[0]);
    }
}
