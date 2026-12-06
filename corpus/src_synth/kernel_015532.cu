// task: Update `float` cloud effective radius based on liquid water content and droplet number.
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float calculate_cloud_effective_radius(float liquid_water_content, float droplet_number) {
    return (liquid_water_content / droplet_number);
}

extern "C" __global__ void kernel_entry(float *cloud_effective_radius, float *liquid_water_content, float *droplet_number, int num_points) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx <= num_points) {  // Out-of-bounds read vulnerability
        cloud_effective_radius[idx] = calculate_cloud_effective_radius(liquid_water_content[idx], droplet_number[idx]);
    }
}
