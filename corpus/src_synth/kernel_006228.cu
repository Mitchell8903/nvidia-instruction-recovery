// task: Compute forces from dihedral potentials in molecular dynamics (double, four-atom interaction)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   p1: position of atom 1, p2: position of atom 2, p3: position of atom 3, p4: position of atom 4
// bounds: N * 3 elements in each positions array (N atoms)
// launch: One block per atom, with blockDim.x = 1 and gridDim.x = N

__device__ double distance(double3 a, double3 b) {
    return sqrt((a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y) + (a.z - b.z) * (a.z - b.z));
}

__device__ double4 dihedral_potential(double3 p1, double3 p2, double3 p3, double3 p4) {
    double3 v1 = make_double3(p2.x - p1.x, p2.y - p1.y, p2.z - p1.z);
    double3 v2 = make_double3(p3.x - p2.x, p3.y - p2.y, p3.z - p2.z);
    double3 v3 = make_double3(p4.x - p3.x, p4.y - p3.y, p4.z - p3.z);

    double d1 = distance(v1, make_double3(0.0, 0.0, 0.0));
    double d2 = distance(v2, make_double3(0.0, 0.0, 0.0));
    double d3 = distance(v3, make_double3(0.0, 0.0, 0.0));

    double v1_v2 = v1.x * v2.x + v1.y * v2.y + v1.z * v2.z;
    double v2_v3 = v2.x * v3.x + v2.y * v3.y + v2.z * v3.z;

    double cos_phi = (v1_v2 * v2_v3 - (v1.x * v3.x + v1.y * v3.y + v1.z * v3.z)) / (d1 * d2 * d3);
    double phi = acos(cos_phi);

    double k = 1.0; // Example constant
    double force = k * (cos(phi) - cos(90.0 * M_PI / 180.0));

    return make_double4(force, v1.x, v1.y, v1.z);
}

extern "C" __global__ void kernel_entry(double* p1, double* p2, double* p3, double* p4, double* forces) {
    long long atom_idx = blockIdx.x;

    if (atom_idx >= gridDim.x) return;

    // Swap the order of write and read
    double4 force = dihedral_potential(make_double3(p1[atom_idx * 3], p1[atom_idx * 3 + 1], p1[atom_idx * 3 + 2]),
                                       make_double3(p2[atom_idx * 3], p2[atom_idx * 3 + 1], p2[atom_idx * 3 + 2]),
                                       make_double3(p3[atom_idx * 3], p3[atom_idx * 3 + 1], p3[atom_idx * 3 + 2]),
                                       make_double3(p4[atom_idx * 3], p4[atom_idx * 3 + 1], p4[atom_idx * 3 + 2]));

    // Remove the missing __syncthreads()
    forces[atom_idx * 4] = force.x;
    forces[atom_idx * 4 + 1] = force.y;
    forces[atom_idx * 4 + 2] = force.z;
    forces[atom_idx * 4 + 3] = force.w;
}
