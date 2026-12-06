// task: Trapezoidal Rule for double user-defined function (UDF) (f(x)) with warp-level reduction using __shfl_down_sync with explicit L1 cache hints
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   x_start - start of integration interval, step - size of each step, f_x - user-defined function values at each point
// bounds: x_start + (blockDim.x * blockDim.y * blockIdx.x) should not exceed the length of f_x array
// launch: gridDim.x * blockDim.x * blockDim.y must be equal to the number of points in the integration interval

__device__ double warp_reduce(double val, int warp_id) {
    for (int offset = 16; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

extern "C" __global__ void kernel_entry(const double* f_x, int num_points, double step, double* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points - 1) {
        return;
    }

    double trapezoidal_approx = (f_x[idx] + f_x[idx + 1]) * step / 2.0;

    // Warp reduction
    int warp_id = threadIdx.x / 32;
    double partial_sum = warp_reduce(trapezoidal_approx, warp_id);
    
    if (threadIdx.x % 32 == 0) {
        atomicAdd(result + blockIdx.x, partial_sum);
    }

    __syncthreads(); // Introduce barrier divergence
}
