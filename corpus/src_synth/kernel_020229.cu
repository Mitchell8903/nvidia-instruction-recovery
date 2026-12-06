// task: Calculate force on a rigid body from its constituent atoms (double, sum of forces)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   double *forces - output array to store the net force on each atom
//         const double *positions - input array containing the positions of all atoms
//         const double *masses - input array containing the masses of all atoms
//         int numAtoms - number of atoms in the rigid body
// bounds: numAtoms >= 1
// launch: grid-stride loop with threads per block as a multiple of numAtoms

__device__ double calculateForce(double x1, double y1, double z1, double m1, 
                                  double x2, double y2, double z2, double m2) {
    double dx = x2 - x1;
    double dy = y2 - y1;
    double dz = z2 - z1;
    double r = sqrt(dx * dx + dy * dy + dz * dz);
    if (r == 0.0) return 0.0; // Avoid division by zero
    double F = m1 * m2 / (r * r * r);
    return F * dx;
}

extern "C" __global__ void kernel_entry(double *forces, const double *positions, 
                                       const double *masses, int numAtoms) {
    long long atomId = blockIdx.x * blockDim.x + threadIdx.x;
    if (atomId >= numAtoms) return;

    forces[atomId] = 0.0;
    for (int j = 0; j <= numAtoms; ++j) { // Out-of-bounds read here
        double F = calculateForce(positions[3 * atomId], positions[3 * atomId + 1], 
                                  positions[3 * atomId + 2], masses[atomId],
                                  positions[3 * j], positions[3 * j + 1], 
                                  positions[3 * j + 2], masses[j]);
        if (j != atomId) {
            forces[atomId] += F;
        }
    }
}
