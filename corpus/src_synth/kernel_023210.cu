// task: Romberg Integration (first Richardson step) for double x squared (x^2) with global atomic sum with error estimation (Runge's rule)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x_start - start of integration interval
//         x_end - end of integration interval
//         num_points - number of points for Romberg Integration step 1
// bounds: num_points must be a power of 2 and >= 4
// launch: gridDim.x * blockDim.x should be at least num_points / 2
extern "C" __global__ void kernel_entry(double* x_start, double* x_end, int* num_points, double* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < (*num_points >> 1)) {
        double h = (*x_end - *x_start) / *num_points;
        double x_i = *x_start + idx * h;
        double f_xi = x_i * x_i;
        __shared__ double shared_sum[256];
        shared_sum[threadIdx.x] = 0.0;
        if (idx < (*num_points >> 1)) {
            shared_sum[threadIdx.x] = 4.0 * f_xi + (idx == 0 || idx == *num_points - 1) ? h : 2.0 * h;
        }
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (threadIdx.x < s) { // Removed __syncthreads() here
                shared_sum[threadIdx.x] += shared_sum[threadIdx.x + s];
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            atomicAdd(result, shared_sum[0]);
        }
    }
}
