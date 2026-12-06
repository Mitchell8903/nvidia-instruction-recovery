// task: Compute `double` sea ice thickness distribution moment tendencies.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   thick: [input] double* - Sea ice thickness array
// bounds: thick is a 2D array with dimensions (nx, ny)
// launch: grid stride loop over the entire array

extern "C" __global__ void kernel_entry(double* thick, int nx, int ny) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= nx || idy >= ny) return;

    double& t = thick[idy * nx + idx];

    // Example operation: compute a simple moment tendency
    t += sin(t);

    // Removed __syncthreads() to introduce race condition
}
