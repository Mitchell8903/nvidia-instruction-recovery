// task: Simulate single-asset GBM path (double, Euler-Maruyama) storing final price.
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    double *prices,       // [out] final prices of the GBM paths
    const double *drifts,  // [in] drift values for each path
    const double *diffusions, // [in] diffusion values for each path
    const double *initial_prices, // [in] initial prices for each path
    const double dt,        // [in] time step size
    const long long num_paths, // [in] number of paths to simulate
    const long long num_steps)   // [in] number of steps per path
{
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_paths)
        return;

    double price = initial_prices[idx];
    for (long long t = 0; t < num_steps; ++t)
    {
        double dW = sqrt(dt) * __sinf(idx + t);
        price += drifts[idx] * dt + diffusions[idx] * dW;
    }
    // Remove the synchronization barrier
    // __syncthreads();
    prices[idx] = price;
}
