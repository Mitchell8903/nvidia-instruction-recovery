// task: Ray-plane intersection test (float3 ray_origin, float3 ray_direction, float4 plane_equation).
// injection_type: oob_write

// args:   ray_origin: origin of the ray as a 3D vector (float3)
// bounds: none
// launch: any valid grid/block configuration

#include <cuda_runtime.h>

__device__ float dotProduct(float3 a, float4 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

extern "C" __global__ void kernel_entry(float3* ray_origins, float3* ray_directions, float4* plane_equations, bool* results, int num_rays) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= num_rays) return;

    float3 ray_origin = ray_origins[idx];
    float3 ray_direction = ray_directions[idx];
    float4 plane_equation = plane_equations[idx];

    float denominator = dotProduct(ray_direction, plane_equation);

    if (fabs(denominator) < 1e-6f) {
        results[idx] = false;
        return;
    }

    float t = -(dotProduct(ray_origin, plane_equation) + plane_equation.w) / denominator;

    if (t >= 0.0f) {
        results[idx + 1] = true; // Out-of-bounds write
    } else {
        results[idx] = false;
    }
}
