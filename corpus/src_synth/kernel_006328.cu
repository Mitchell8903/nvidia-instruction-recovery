// task: Calculate mutual inductance between two current loops (double, numerical integration of Biot-Savart components)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double *result, const double *loop1, const double *loop2, int n_points, double loop1_radius, double loop2_radius, double dx) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_points) return;

    double r1x, r1y, r1z, r2x, r2y, r2z, bx, by, bz, distance, term;
    // result[idx] = 0.0; // Removed the initialization to introduce WAW race

    for (int i = -5; i <= 5; ++i) {
        for (int j = -5; j <= 5; ++j) {
            for (int k = -5; k <= 5; ++k) {
                r1x = idx * dx + i * dx / 2.0;
                r1y = j * dx / 2.0;
                r1z = k * dx / 2.0;

                r2x = (idx - n_points / 2.0) * dx + i * dx / 2.0;
                r2y = j * dx / 2.0;
                r2z = k * dx / 2.0;

                distance = sqrt(r1x*r1x + r1y*r1y + r1z*r1z) * loop1_radius;
                term = (r2y * r1z - r2z * r1y) / (distance * distance * distance);
                // result[idx] += term; // Removed the atomicAdd to introduce WAW race

                distance = sqrt(r1x*r1x + r1y*r1y + r1z*r1z) * loop2_radius;
                term = -(r2z * r1x - r2x * r1z) / (distance * distance * distance);
                // result[idx] += term; // Removed the atomicAdd to introduce WAW race
            }
        }
    }

    __syncthreads();
}
