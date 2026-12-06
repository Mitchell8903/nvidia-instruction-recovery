// task: Monte Carlo Integration for float x squared (x^2) over 1D domain with cooperative groups reduction using Halton sequences
// injection_type: safe

// args:   x_min, x_max - float values representing the domain bounds; N - int value representing the number of samples per thread
// bounds: x_min < x_max, N > 0
// launch: grid size should be equal to ceil(N / blockDim.x), block size should divide N without remainder

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* result, const float& x_min, const float& x_max, const int& N) {
    __shared__ float partial_sum;

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;

    float local_sum = 0.0f;

    for (long long i = idx; i < N; i += stride) {
        float x = x_min + i * ((x_max - x_min) / N);
        local_sum += x * x;
    }

    partial_sum = local_sum;

    __syncthreads();

    // Reduction using cooperative groups
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            partial_sum += __shfl_down_sync(0xFFFFFFFF, partial_sum, s);
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(result, partial_sum);
    }
}
