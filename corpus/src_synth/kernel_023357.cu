// task: Simpson's 1/3 Rule for double Gaussian-like function (exp(-x^2)) with per-block partial sums to global memory with vector loads
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x_start: start of integration range, x_end: end of integration range, num_points: number of points in the integral
// bounds: x_start < x_end, num_points is even
// launch: grid size * block size = num_points / 2

__device__ double gaussian(double x) {
    return exp(-x * x);
}

extern "C" __global__ void kernel_entry(char* d_result, const char* d_x, long long num_points, float dx) {
    extern __shared__ double s_partial_sum[];

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long global_idx = static_cast<long long>(idx) * 2;

    if (global_idx < num_points - 1) {
        double y0 = gaussian(d_x[global_idx]);
        double y1 = gaussian(d_x[global_idx + 1]);
        s_partial_sum[threadIdx.x] = dx / 3.0 * (y0 + 4.0 * gaussian(d_x[global_idx + 1]) + y1);
    } else {
        s_partial_sum[threadIdx.x] = 0.0;
    }

    // Removed __syncthreads() here to introduce WAR race
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            s_partial_sum[threadIdx.x] += s_partial_sum[threadIdx.x + stride];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        d_result[blockIdx.x * sizeof(double)] = static_cast<char>(s_partial_sum[0]);
    }
}
