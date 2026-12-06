// task: Apply `double` source terms for external forces (e.g., stellar wind).
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const double* __restrict__ src_terms,  // [in] Source terms for external forces
    double* __restrict__ state,          // [out] State to be updated
    int nx,                              // [in] Number of grid points in x-direction
    int ny                               // [in] Number of grid points in y-direction
) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= nx || idy >= ny) return;

    const long long linear_idx = idy * nx + idx;

    // Update state with source terms without atomicity
    state[linear_idx] = src_terms[linear_idx];  // WAW data race here

    __syncthreads();
}
