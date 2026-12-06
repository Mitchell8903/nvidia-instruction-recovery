// task: Compute the dipole moment of each molecule in a system (double, segmented sum).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   p: positions of atoms (double), q: charges of atoms (double), r: result array (double)
// bounds: p and q must have the same length nAtoms, r must have length nMolecules * 3
// launch: gridDim.x = nMolecules / blockDim.x + 1, blockDim.x = any value

__device__ void compute_moment(double px, double py, double pz, double qx, double qy, double qz, double &mx, double &my, double &mz) {
    mx += qx * (py - qy);
    my += qx * (pz - qz);
    mz += qx * (px - px);
}

extern "C" __global__ void kernel_entry(double *p, double *q, double *r) {
    int moleculeId = blockIdx.x;
    if (moleculeId >= gridDim.x) return;

    const int nAtoms = 3; // Number of atoms per molecule
    long long atomIdx = static_cast<long long>(moleculeId) * nAtoms;
    
    double mx = 0.0, my = 0.0, mz = 0.0;

    for (int i = 0; i < nAtoms; ++i) {
        int idx = atomIdx + i;
        double px = p[idx * 3];
        double py = p[idx * 3 + 1];
        double pz = p[idx * 3 + 2];
        double qx = q[idx]; // OOB READ: qx should be q[idx + 1]
        compute_moment(px, py, pz, qx, qx, qx, mx, my, mz);
    }

    r[moleculeId * 3] = mx;
    r[moleculeId * 3 + 1] = my;
    r[moleculeId * 3 + 2] = mz;
}
