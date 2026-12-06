// task: Test `double` ray-sphere intersection for radiative transfer.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   r_origin[3] - origin of the ray (x, y, z)
//        r_direction[3] - direction of the ray (x, y, z)
//        s_center[3] - center of the sphere (x, y, z)
//        s_radius - radius of the sphere
// bounds: None
// launch: 1D block, 1D grid, shared memory not used

extern "C" __global__ void kernel_entry(double* r_origin, double* r_direction, double* s_center, double* s_radius, int* result) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Ensure bounds check
    if (idx >= 1) return;

    double ox = r_origin[0];
    double oy = r_origin[1];
    double oz = r_origin[2];
    double dx = r_direction[0];
    double dy = r_direction[1];
    double dz = r_direction[2];
    double cx = s_center[0];
    double cy = s_center[1];
    double cz = s_center[2];
    double radius = *s_radius;

    // Calculate vector from ray origin to sphere center
    double ex = cx - ox;
    double ey = cy - oy;
    double ez = cz - oz;

    // Compute quadratic equation coefficients
    double a = dx * dx + dy * dy + dz * dz;
    double b = 2.0 * (dx * ex + dy * ey + dz * ez);
    double c = ex * ex + ey * ey + ez * ez - radius * radius;

    // Compute discriminant
    double disc = b * b - 4.0 * a * c;

    if (disc < 0) {
        *result = 0; // No intersection
    } else {
        double sqrt_disc = sqrt(disc);
        double t1 = (-b - sqrt_disc) / (2.0 * a);
        double t2 = (-b + sqrt_disc) / (2.0 * a);

        if (t1 >= 0 || t2 >= 0) {
            atomicExch(result, 1); // Intersection
        } else {
            atomicExch(result, 0); // No intersection
        }
    }
}
