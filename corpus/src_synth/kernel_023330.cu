// task: Romberg Integration (first Richardson step) for float polynomial (ax^3+bx^2+cx+d) with per-block partial sums to global memory with error estimation (Runge's rule)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x (input float array), n (number of elements), a, b, c, d (coefficients of the polynomial)
// bounds: n > 0, x is aligned to float, a, b, c, d are scalars
// launch: gridDim.x * blockDim.x >= n

__device__ float poly(float x, float a, float b, float c, float d) {
    return a*x*x*x + b*x*x + c*x + d;
}

extern "C" __global__ void kernel_entry(const float* x, int n, float a, float b, float c, float d, float* partial_sums, float* errors) {
    extern __shared__ float sdata[];

    unsigned int tid = threadIdx.x;
    unsigned int bid = blockIdx.x;

    if (tid >= n) return;

    float result = poly(x[tid], a, b, c, d);
    sdata[tid] = result; // Out-of-bounds read here
    __syncthreads();

    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        partial_sums[bid] = sdata[0];

        if (bid > 0) {
            float lower_sum = partial_sums[bid - 1];
            float upper_sum = partial_sums[bid];
            errors[bid] = (upper_sum - lower_sum) / 15.0f;
        }
    }
}
