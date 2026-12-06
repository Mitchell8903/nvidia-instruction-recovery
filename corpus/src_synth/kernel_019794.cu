// task: Calculate Coulombic forces between atom pairs (double precision).
// injection_type: safe

#include <cuda_runtime.h>

// args:   q1[] - charge of each atom (float), pos1[] - position of each atom (double*), numAtoms - number of atoms (int)
// bounds: 0 <= i, j < numAtoms; pos1[i] = [x, y, z]
// launch: gridDim.x * blockDim.x >= numAtoms

__device__ double distance(double3 pos1, double3 pos2) {
    double dx = pos1.x - pos2.x;
    double dy = pos1.y - pos2.y;
    double dz = pos1.z - pos2.z;
    return sqrt(dx * dx + dy * dy + dz * dz);
}

__device__ double coulombicForce(double charge1, double charge2, double r) {
    const double kEps = 8.98755e9; // Coulomb constant
    return kEps * charge1 * charge2 / (r * r);
}

extern "C" __global__ void kernel_entry(float* q1, double* pos1, double* force, int numAtoms) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= numAtoms) return;

    double3 pos_i = {pos1[i * 3], pos1[i * 3 + 1], pos1[i * 3 + 2]};
    double force_x = 0.0, force_y = 0.0, force_z = 0.0;
    
    for (int j = 0; j < numAtoms; ++j) {
        if (i == j) continue;

        double3 pos_j = {pos1[j * 3], pos1[j * 3 + 1], pos1[j * 3 + 2]};
        double r = distance(pos_i, pos_j);
        double f = coulombicForce(q1[i], q1[j], r);

        double dx = pos_j.x - pos_i.x;
        double dy = pos_j.y - pos_i.y;
        double dz = pos_j.z - pos_i.z;

        force_x += f * (dx / r);
        force_y += f * (dy / r);
        force_z += f * (dz / r);
    }

    atomicAdd(&force[i], force_x);
    atomicAdd(&force[i + numAtoms], force_y);
    atomicAdd(&force[i + 2 * numAtoms], force_z);
}
