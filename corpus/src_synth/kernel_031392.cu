// task: Evaluate PVT properties from correlations (double, e.g., Standing's correlations)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   p_in: input pressure array, t_in: input temperature array, rho_out: output density array, n: number of elements
// bounds: n > 0
// launch: grid-stride loop

__device__ double standing_correlation(double p, double t) {
    // Example Standing's correlation formula (simplified)
    return p * t;
}

extern "C" __global__ void kernel_entry(const double* p_in, const double* t_in, double* rho_out, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Bounds check
    if (idx < 0 || idx >= n) return;

    // Initialize shared memory (if needed)
    __shared__ double p_shared[256], t_shared[256];
    p_shared[threadIdx.x] = p_in[idx];
    t_shared[threadIdx.x] = t_in[idx];

    __syncthreads();

    // Compute property using helper function
    rho_out[idx] = standing_correlation(p_shared[threadIdx.x], t_shared[threadIdx.x]);
    
    // WAW race injection: Remove the if (threadIdx.x == 0) guard that serialises writes from multiple threads to one slot.
    rho_out[idx] += threadIdx.x;  // Each thread writes a different value, leading to a WAW race
}
