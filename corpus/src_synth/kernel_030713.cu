// task: Ray Tracing 3D calculation of direct sound path (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   ray_origin[3] - float pointer to the origin of the ray
//         ray_direction[3] - float pointer to the direction of the ray
//         sphere_center[3] - float pointer to the center of the sphere
//         sphere_radius - float representing the radius of the sphere
// bounds: none
// launch: grid size (1, 1, 1), block size (1, 1, 1)
extern "C" __global__ void kernel_entry(const float* ray_origin, const float* ray_direction, const float* sphere_center, float sphere_radius) {
    // Calculate the coefficients of the quadratic equation
    float a = ray_direction[0] * ray_direction[0] + ray_direction[1] * ray_direction[1] + ray_direction[2] * ray_direction[2];
    float b = 2.0f * (ray_origin[0] * ray_direction[0] + ray_origin[1] * ray_direction[1] + ray_origin[2] * ray_direction[2]);
    float c = ray_origin[0] * ray_origin[0] + ray_origin[1] * ray_origin[1] + ray_origin[2] * ray_origin[2] - sphere_radius * sphere_radius;

    // Calculate the discriminant
    float discriminant = b * b - 4.0f * a * c;

    if (discriminant >= 0.0f) {
        __syncthreads(); // Missing synchronization barrier

        // Calculate the two possible t values
        float sqrt_discriminant = sqrt(discriminant);
        float t1 = (-b - sqrt_discriminant) / (2.0f * a);
        float t2 = (-b + sqrt_discriminant) / (2.0f * a);

        // Check if either t is positive
        if (t1 > 0.0f || t2 > 0.0f) {
            // Direct sound path calculation
            float t = max(t1, t2);
            float hit_point[3] = { ray_origin[0] + t * ray_direction[0], ray_origin[1] + t * ray_direction[1], ray_origin[2] + t * ray_direction[2] };
            // Further processing can be done here with hit_point
        }
    }
}
