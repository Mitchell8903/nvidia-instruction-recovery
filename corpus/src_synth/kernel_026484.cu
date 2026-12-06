// task: Compute 2D integral of $f(x,y)$ with Antithetic Variates, PCG64 RNG, per-thread state, and Kahan summation (double), fusing with exponentiation.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   f - function to integrate, x0 - start of x range, xf - end of x range, y0 - start of y range, yf - end of y range, nx - number of points in x direction, ny - number of points in y direction
// bounds: 0 <= x0 < xf, 0 <= y0 < yf, nx > 0, ny > 0
// launch: (nx + blockDim.x - 1) / blockDim.x threads per block, (ny + blockDim.y - 1) / blockDim.y blocks per grid

__device__ double fast_exp(double x) {
    return exp(x);
}

extern "C" __global__ void kernel_entry(double* f, double* result, int nx, int ny, double x0, double xf, double y0, double yf) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= nx || idy >= ny) return;

    double sum = 0.0;
    double carry = 0.0;

    __shared__ double shared_sum[32];
    shared_sum[threadIdx.x] = 0.0;
    // __syncthreads();  // Removed synchronization barrier

    for (int i = idx; i < nx; i += blockDim.x) {
        for (int j = idy; j < ny; j += blockDim.y) {
            double x = x0 + (i + 0.5) * (xf - x0) / nx;
            double y = y0 + (j + 0.5) * (yf - y0) / ny;

            double fx = f[i * ny + j];
            double kahan_sum = sum + fx;
            carry += (kahan_sum - sum) - fx;
            sum = kahan_sum;
        }
    }

    shared_sum[threadIdx.x] = sum + carry;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_sum[threadIdx.x] += shared_sum[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(result, shared_sum[0]);
    }
}
