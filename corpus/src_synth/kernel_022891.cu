// task: Evaluate fitness (double) for a particle, involving complex mathematical functions.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   pos - position of the particle (3 floats)
// bounds: none
// launch: one block per particle with 1 thread

extern "C" __global__ void kernel_entry(double *fitness, const float *pos) {
    long long idx = blockIdx.x;
    double x = static_cast<double>(pos[idx * 3]);
    double y = static_cast<double>(pos[idx * 3 + 1]);
    double z = static_cast<double>(pos[idx * 3 + 2]);

    // Example fitness function: (x^2 + y^2 + z^2) * sin(x) * cos(y) * tan(z)
    double term1 = x * x + y * y + z * z;
    double term2 = sin(x);
    double term3 = cos(y);
    double term4 = tan(z);

    // Bounds check for division by zero
    if (term4 == 0.0) {
        fitness[idx] = -1.0; // Invalid value
    } else {
        fitness[idx] = term1 * term2 * term3 * term4;
    }

    // Removed __syncthreads() to introduce WAR data race
}
