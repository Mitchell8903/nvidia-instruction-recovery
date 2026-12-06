// task: Trapezoidal Rule for fixed-point (int16) UDF lookup (f(x)) from global memory, accumulating in float
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   udf: uniform discrete function values, x: query points, n: number of intervals
// bounds: udf is at least 2 elements long, x has at least n+1 elements, n > 0
// launch: grid-stride loop with one block per interval

__device__ float trapezoidal_rule(int16_t* udf, int16_t* x, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return 0.0f;

    int16_t y0 = udf[i];
    int16_t y1 = udf[i+1];
    float dx = static_cast<float>(x[i+1] - x[i]) / static_cast<int16_t>(0xFFFF);

    return (y0 + y1) * dx * 0.5f;
}

extern "C" __global__ void kernel_entry(int16_t* udf, int16_t* x, float* result, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n - 1) return;

    __shared__ float partial_sum[32];
    float sum = trapezoidal_rule(udf, x, n);
    
    int tid = threadIdx.x;
    partial_sum[tid] = sum; // Removed atomicAdd
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            partial_sum[tid] += partial_sum[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(result, partial_sum[0]);
    }
}
