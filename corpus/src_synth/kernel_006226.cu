// task: Perform molecular dynamics: compute forces from bond potentials (double, atomic adds to force array)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   pos - positions of atoms (float4 *), numAtoms - number of atoms (int),
//         bondA1 - atom indices for bond 1 (int *), bondA2 - atom indices for bond 2 (int *),
//         bondK - force constants for bonds (double *), bondR0 - rest lengths for bonds (double *),
//         forces - output array of forces (float4 *)
// bounds: numAtoms <= 65535, bondA1 and bondA2 indices < numAtoms
// launch: gridDim.x = ceil(numAtoms / blockDim.x)
extern "C" __global__ void kernel_entry(float4 *pos, int numAtoms, int *bondA1, int *bondA2,
                                       double *bondK, double *bondR0, float4 *forces) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numAtoms) return;

    __shared__ double sharedForces[4];
    sharedForces[0] = 0.0;
    sharedForces[1] = 0.0;
    sharedForces[2] = 0.0;
    sharedForces[3] = 0.0;
    __syncthreads();

    float4 posA1 = pos[bondA1[idx]]; // Original line
    float4 posA2 = pos[bondA2[idx] + 1]; // Modified line: out-of-bounds read
    double dx = posA1.x - posA2.x;
    double dy = posA1.y - posA2.y;
    double dz = posA1.z - posA2.z;
    double r = sqrt(dx * dx + dy * dy + dz * dz);

    if (r > 0.0) {
        double dr = r - bondR0[idx];
        double f = bondK[idx] * dr / r;
        sharedForces[0] += f * dx;
        sharedForces[1] += f * dy;
        sharedForces[2] += f * dz;
    }

    __syncthreads();
    forces[idx].x += __fadd_rn(sharedForces[0], 0.0);
    forces[idx].y += __fadd_rn(sharedForces[1], 0.0);
    forces[idx].z += __fadd_rn(sharedForces[2], 0.0);
}
