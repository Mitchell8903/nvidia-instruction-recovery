// task: MD potential energy calculation for non-bonded interactions (double, sum over pairs).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   double* positions - input array of atomic positions [3*N]
//        float* charges    - input array of atomic charges [N]
//        double* forces    - output array for calculated forces [3*N]
//        int N             - number of atoms
// bounds: N > 0
// launch: grid-stride loop, block size multiple of warp size (e.g., 16)
extern "C" __global__ void kernel_entry(double* positions, float* charges, double* forces, int N) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    double fx = 0.0, fy = 0.0, fz = 0.0;
    for (int j = 0; j < N; ++j) {
        if (i != j) {
            const double dx = positions[3*i + 0] - positions[3*j + 0];
            const double dy = positions[3*i + 1] - positions[3*j + 1];
            const double dz = positions[3*i + 2] - positions[3*j + 2];
            const double r = sqrt(dx*dx + dy*dy + dz*dz);
            const double qiqj = charges[i] * charges[j];
            const double fij = qiqj / (r*r*r);

            fx += dx * fij;
            fy += dy * fij;
            fz += dz * fij;
        }
    }

    // Removed __syncthreads()
    forces[3*i + 0] = fx; // Race here
    forces[3*i + 1] = fy; // Race here
    forces[3*i + 2] = fz; // Race here
}
