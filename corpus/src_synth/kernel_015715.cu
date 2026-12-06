// task: Update `double` cloud ice particle fall speeds.
// injection_type: safe

#include <cuda_runtime.h>

// args:   iceParticles: pointer to array of double values representing cloud ice particle fall speeds
// bounds: iceParticles is a valid pointer, numParticles > 0
// launch: one block per particle, one thread per block

__device__ double calculateFallSpeed(double mass, double density, double dragCoefficient) {
    const double g = 9.81; // acceleration due to gravity in m/s^2
    const double area = M_PI * pow(mass / (4 * density), 2); // assuming spherical particles
    return sqrt((2 * g * mass) / (density * dragCoefficient * area));
}

extern "C" __global__ void kernel_entry(double* iceParticles, int numParticles) {
    long long idx = blockIdx.x;
    if (idx < numParticles) {
        double mass = iceParticles[idx]; // assuming mass is stored in the array
        double density = 920; // density of water ice in kg/m^3
        double dragCoefficient = 1.5e-4; // typical value for spherical particles

        double newSpeed = calculateFallSpeed(mass, density, dragCoefficient);
        if (newSpeed > 0) {
            iceParticles[idx] = newSpeed;
        }
    }
}
