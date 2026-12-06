// task: Update `double` cloud effective radius for ice crystals.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in_cloud_effective_radius: input array of double values representing cloud effective radii
// bounds: in_cloud_effective_radius has a size of at least gridDim.x * blockDim.x
// launch: 1D launch with one block per thread

extern "C" __global__ void kernel_entry(double* in_cloud_effective_radius) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    // Example operation: update cloud effective radius
    double updated_radius = in_cloud_effective_radius[idx] * 1.1; // Increase by 10%

    // Ensure bounds are not violated by clamping the value
    const double min_radius = 0.0;
    const double max_radius = 100.0;
    updated_radius = fmax(min_radius, fmin(max_radius, updated_radius));

    in_cloud_effective_radius[idx] = updated_radius; // Race condition here: no __syncthreads()
}
