// task: Quantile computation for 1D float array using shared memory histogram
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data: input float array, n: number of elements, q: target quantile (0 <= q <= 1)
// bounds: 0 <= n <= 1024 * 1024; 0 <= q <= 1
// launch: gridDim.x = ceil(n / 512), blockDim.x = min(512, n)

__device__ float quantile_kernel(float* data, int n, float q) {
    __shared__ int histogram[257];
    for (int i = threadIdx.x; i < 257; ++i) {
        histogram[i] = 0;
    }
    __syncthreads();

    for (long long i = blockIdx.x * blockDim.x + threadIdx.x; i <= n; i += blockDim.x * gridDim.x) { // Change '<' to '<='
        int bin = __float2int_rn(data[i] * 256.0f);
        atomicAdd(&histogram[min(bin, 256)], 1);
    }
    __syncthreads();

    float cumulative = 0.0f;
    for (int i = threadIdx.x; i < 257; ++i) {
        cumulative += histogram[i];
        if (cumulative >= n * q) {
            return static_cast<float>(i) / 256.0f;
        }
    }

    return -1.0f; // Should never reach here due to bounds check
}

extern "C" __global__ void kernel_entry(float* data, int n, float q, float* result) {
    *result = quantile_kernel(data, n, q);
}
