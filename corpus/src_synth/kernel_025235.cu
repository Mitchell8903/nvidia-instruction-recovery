// task: General: Perform dot product for `int8` quantized vectors (GEMM-like)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const int8_t* a, const int8_t* b, int32_t* c, int n) {
    __shared__ int32_t sdata[32];

    long long tid = threadIdx.x + blockIdx.x * blockDim.x;
    int32_t sum = 0;

    if (tid < n) {
        for (int i = 0; i <= n; i += blockDim.x) { // Change from "i < n" to "i <= n"
            int ai = a[tid];
            int bi = b[i + blockIdx.x * blockDim.x]; // No change here
            sum += static_cast<int32_t>(ai) * bi;
        }
    }

    sdata[threadIdx.x] = sum;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sdata[threadIdx.x] += sdata[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        c[blockIdx.x] = sdata[0];
    }
}
