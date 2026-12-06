// task: Riemann Left Sum for float polynomial (ax^3+bx^2+cx+d) with global atomic sum with vector loads
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data - pointer to input data, n - number of elements, a, b, c, d - coefficients of the polynomial
// bounds: data is at least n floats, n > 0
// launch: grid stride loop, 1D block

__device__ float polynomial(float x, float a, float b, float c, float d) {
    return a * x * x * x + b * x * x + c * x + d;
}

extern "C" __global__ void kernel_entry(const float* data, int n, float a, float b, float c, float d, float* result) {
    extern __shared__ float s_data[];

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float x = static_cast<float>(idx);
    s_data[threadIdx.x] = polynomial(x, a, b, c, d);
    
    // Removed the syncthreads here
    for (long long stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride && idx + stride < n) {
            s_data[threadIdx.x] += s_data[threadIdx.x + stride];
        }
        __syncthreads(); // Added back the syncthreads here
    }

    if (threadIdx.x == 0) {
        atomicAdd(result, s_data[0]);
    }
}
