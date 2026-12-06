// task: Calculate `double` precision drag force based on relative velocity (double3)
// injection_type: waw_data_race

#include <cuda_runtime.h>
#define PI 3.14159265358979323846

__device__ double3 calculateRelativeVelocity(double3 v1, double3 v2) {
    return make_double3(v1.x - v2.x, v1.y - v2.y, v1.z - v2.z);
}

__device__ double dragForce(double relativeSpeed, double dragCoefficient, double area) {
    return 0.5 * dragCoefficient * area * PI * relativeSpeed * relativeSpeed;
}

extern "C" __global__ void kernel_entry(
    const double3* velocities,
    const double* dragCoefficients,
    const double* areas,
    double* forces,
    int numParticles
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numParticles) return;

    double3 v1 = velocities[idx];
    double3 v2 = velocities[(idx + 1) % numParticles]; // Wrap around for simplicity
    double3 relativeVelocity = calculateRelativeVelocity(v1, v2);
    double speed = sqrt(relativeVelocity.x * relativeVelocity.x +
                        relativeVelocity.y * relativeVelocity.y +
                        relativeVelocity.z * relativeVelocity.z);

    double force = dragForce(speed, dragCoefficients[idx], areas[idx]);
    forces[idx] = force; // Remove atomic operation to introduce WAW race
}
