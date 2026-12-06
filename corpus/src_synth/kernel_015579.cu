// task: Determine `double` ocean vertical heat flux due to mixing.
// injection_type: safe

#include <cuda_runtime.h>

// args:   depth: double*, [1:n], depths at which temperature is measured
//         temp:  double*, [1:n], temperatures at each depth
//         n:     int,      [1:], number of depth points
// bounds: n >= 2
// launch: grid stride loop, n threads per block, max 1024 threads/block

__device__ double compute_heat_flux(double depth_i, double depth_j, double temp_i, double temp_j) {
    return (temp_j - temp_i) / (depth_j - depth_i);
}

extern "C" __global__ void kernel_entry(double* heat_flux, const double* depth, const double* temp, int n) {
    if (blockIdx.x * blockDim.x + threadIdx.x >= n - 1) return;

    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    double depth_i = depth[index];
    double depth_j = depth[index + 1];
    double temp_i = temp[index];
    double temp_j = temp[index + 1];

    heat_flux[index] = compute_heat_flux(depth_i, depth_j, temp_i, temp_j);
}
