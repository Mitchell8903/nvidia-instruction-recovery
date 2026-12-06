// task: Compute exchange-correlation potential in DFT (double, LDA/GGA approximation evaluation)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   rho_in: input density grid (float), rho_out: output exchange-correlation potential (float)
// bounds: rho_in and rho_out are 1D arrays of size N with bounds [0, N-1]
// launch: gridDim.x = ceil(N / blockDim.x)

__device__ double compute_exchange(double rho) {
    return -3.0 * rho * log(rho);
}

__device__ double compute_correlation(double rho) {
    return 2.0 * rho * (log(2.0) - 1.5 + 0.5 * rho);
}

extern "C" __global__ void kernel_entry(float* rho_in, float* rho_out, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    double rho = rho_in[idx];
    double vxc = compute_exchange(rho);  // Removed syncthreads() here
    __syncthreads();  // Added syncthreads() here
    vxc += compute_correlation(rho);

    rho_out[idx] = static_cast<float>(vxc);
}
