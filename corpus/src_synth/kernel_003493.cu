// task: Generate camera rays for a panoramic 360-degree view (float3, spherical mapping)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float *out_rays,
    int width,
    int height) {
    
    // Calculate the pixel coordinates
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 0 || x >= width || y < 0 || y >= height) {
        return; // Bounds check
    }

    // Convert to normalized screen coordinates
    float u = (2.0f * x / width) - 1.0f;
    float v = (2.0f * y / height) - 1.0f;

    // Convert spherical coordinates to Cartesian coordinates
    float theta = atan2(v, u); // Azimuthal angle
    float phi = acos(u * u + v * v); // Polar angle

    // Calculate the ray direction in camera space
    float sin_theta = sin(theta);
    float cos_theta = cos(theta);
    float sin_phi = sin(phi);
    float cos_phi = cos(phi);

    __syncthreads(); // Missing barrier here

    out_rays[(y * width + x) * 3] = sin_phi * cos_theta; // Ray direction X
    out_rays[(y * width + x) * 3 + 1] = sin_phi * sin_theta; // Ray direction Y
    out_rays[(y * width + x) * 3 + 2] = cos_phi; // Ray direction Z
}
