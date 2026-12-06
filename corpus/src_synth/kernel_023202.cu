// task: 2D Trapezoidal Rule for double cosine product (cos(x)*cos(y)) on a grid with global atomic sum using __fmaf for evaluation
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ double safe_fma(double a, double b, double c) {
    return __fmaf_rn(a, b, c);
}

extern "C" __global__ void kernel_entry(int width, int height, double *input, double *output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < width && idy < height) {
        double x = static_cast<double>(idx);
        double y = static_cast<double>(idy);

        double result = safe_fma(cos(x), cos(y), 0.0);
        __syncthreads(); // Divergent barrier
        atomicAdd(output, result);
    }
}
