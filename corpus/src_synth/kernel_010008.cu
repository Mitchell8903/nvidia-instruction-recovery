// task: Propagate an ensemble of Heston paths (double) for one time step, storing intermediate prices in shared memory.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   d_prices: pointer to the input prices array
// bounds: grid.x * blockDim.x must equal the number of Heston paths
// launch: 1 block per path, 1 thread per price within a path

__device__ double sqrt(double x) {
    return ::sqrt(x);
}

extern "C" __global__ void kernel_entry(double* d_prices) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    double& price = d_prices[idx];

    // Shared memory for intermediate calculation
    __shared__ double shared_price[1];
    shared_price[threadIdx.x] = price;

    // Perform the propagation (example: simple exponential growth)
    double new_price = shared_price[threadIdx.x] * 1.05; // Example growth rate

    // Write back to global memory without synchronization
    d_prices[idx] = new_price;
}
