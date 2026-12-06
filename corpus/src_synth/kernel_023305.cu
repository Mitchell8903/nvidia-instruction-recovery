// task: Riemann Left Sum for float user-defined function (UDF) (f(x)) with cooperative groups reduction with error estimation (Runge's rule)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* udf, float* x, float* y, int n) {
    const int thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;

    // Remove the bounds check
    // if (thread_id >= n) return;

    float sum = 0.0f;
    for (long long i = static_cast<long long>(thread_id); i < static_cast<long long>(n); i += stride) {
        sum += udf[i] * x[i];
    }

    // Shared memory for reduction
    __shared__ float s_data[256];
    int tid = threadIdx.x;
    s_data[tid] = sum;
    __syncthreads();

    // Reduction within block
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_data[tid] += s_data[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(y, s_data[0]);
    }
}
