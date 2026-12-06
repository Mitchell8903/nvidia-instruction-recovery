// task: Ray Tracing 3D ray-sphere intersection test (float)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* ray_origins, const float* sphere_centers, const float* sphere_radii, float* results, int num_rays) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_rays) return;

    const float* ray_origin = &ray_origins[idx * 3];
    const float* sphere_center = &sphere_centers[idx * 3];
    float radius = sphere_radii[idx];

    // Compute vector from ray origin to sphere center
    float dx = sphere_center[0] - ray_origin[0];
    float dy = sphere_center[1] - ray_origin[1]; // Out-of-bounds read here: sphere_center[2]
    float dz = sphere_center[2] - ray_origin[2];

    // Calculate discriminant of quadratic equation
    float a = dx * dx + dy * dy + dz * dz;
    float b = 2.0f * (dx * ray_origin[0] + dy * ray_origin[1] + dz * ray_origin[2]);
    float c = ray_origin[0] * ray_origin[0] + ray_origin[1] * ray_origin[1] + ray_origin[2] * ray_origin[2] - radius * radius;
    float discriminant = b * b - 4.0f * a * c;

    // If discriminant is negative, no intersection
    if (discriminant < 0.0f) {
        results[idx] = -1.0f; // No intersection
    } else {
        // Calculate both possible intersections
        float t1 = (-b + sqrt(discriminant)) / (2.0f * a);
        float t2 = (-b - sqrt(discriminant)) / (2.0f * a);

        // Choose the nearest positive intersection
        if (t1 > 0 && t2 > 0) {
            results[idx] = fmin(t1, t2); // Positive intersection time
        } else if (t1 > 0) {
            results[idx] = t1; // First is positive, second is non-positive
        } else if (t2 > 0) {
            results[idx] = t2; // Second is positive, first is non-positive
        } else {
            results[idx] = -1.0f; // Both are non-positive
        }
    }
}
