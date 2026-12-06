// task: Check for down-and-in barrier crossing for MC paths (double).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   price: current stock price, strike: option strike price, barrier: down-and-in barrier, dt: time step
// bounds: price, strike, barrier are non-negative, dt is positive
// launch: grid size x = number of paths, block size y = 1 thread per path

extern "C" __global__ void kernel_entry(double* price, double* strike, double* barrier, double* result, int num_paths) {
    long long idx = blockIdx.x * blockDim.y + threadIdx.y;
    if (idx >= num_paths) return;

    __shared__ double s_price[1];
    s_price[0] = price[idx];
    __syncthreads();

    if (s_price[0] < barrier[idx]) {
        result[idx] = 1.0; // Down-and-in barrier crossed
    } else {
        result[idx] = 0.0;
    }
}
