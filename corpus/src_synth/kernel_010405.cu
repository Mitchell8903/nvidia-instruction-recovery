// task: FDM update step using `__double2` for paired stock price points (double).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   d_in: input paired stock prices, d_out: output updated prices
// bounds: gridDim.x * blockDim.x pairs within bounds
// launch: one block per pair

extern "C" __global__ void kernel_entry(double2* d_in, double2* d_out) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    double2 in_price = d_in[idx];
    double2 updated_price;

    // Example update logic: simple scaling
    updated_price.x = in_price.x * 1.05;  // Assuming a 5% increase
    updated_price.y = in_price.y * 1.05;  // Assuming a 5% increase

    if (threadIdx.x % 2 == 0) { __syncthreads(); }  // Introduce barrier divergence

    d_out[idx] = updated_price;
}
