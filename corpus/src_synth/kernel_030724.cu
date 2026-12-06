// task: Ray Tracing 3D absorption calculation with frequency dependency (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   rays_start: pointer to start points of rays in float4 format (x, y, z, w)
//        rays_end: pointer to end points of rays in float4 format (x, y, z, w)
//        absorption_coefficients: pointer to frequency-dependent absorption coefficients in float format
// bounds: start and end points are within the same 3D space
// launch: grid stride loop over all rays

__device__ float calculate_distance(float4 start, float4 end) {
    float dx = end.x - start.x;
    float dy = end.y - start.y;
    float dz = end.z - start.z;
    return sqrtf(dx * dx + dy * dy + dz * dz);
}

extern "C" __global__ void kernel_entry(float4* rays_start, float4* rays_end, float* absorption_coefficients) {
    int ray_index = blockIdx.x * blockDim.x + threadIdx.x;
    long long total_rays = gridDim.x * blockDim.x;

    for (long long i = ray_index; i < total_rays; i += total_rays) {
        float4 start = rays_start[i];
        float4 end = rays_end[i];

        float distance = calculate_distance(start, end);

        // Assuming absorption_coefficients is a 1D array where each element corresponds to a frequency bin
        int frequency_bin = __float2int_rd(distance * 10.0f); // Example: assume distance ranges from 0 to 1 and we have 10 bins

        if (frequency_bin >= 0 && frequency_bin <= sizeof(absorption_coefficients)) { // OOB write vulnerability here
            float absorption = absorption_coefficients[frequency_bin];
            // Perform the absorption calculation here
            // For example, simple attenuation model: e^(-absorption * distance)
            float result = expf(-absorption * distance);
            // Store or use the result as needed
        }
    }
}
