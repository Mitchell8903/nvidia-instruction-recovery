// task: Compute molecular polarizability tensor elements using finite field approach, double precision.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   nAtoms: int - number of atoms
//         positions: double* - array of atomic positions [x0, y0, z0, x1, y1, z1, ...]
//         charges: double* - array of atomic charges [q0, q1, ...]
//         polarizability: double* - output tensor [xx, xy, xz, yy, yz, zz]
// bounds: nAtoms > 0
// launch: grid-stride loop
extern "C" __global__ void kernel_entry(int nAtoms, const double *positions, const double *charges, double *polarizability) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < nAtoms) {
        double xx = 0.0, xy = 0.0, xz = 0.0;
        double yy = 0.0, yz = 0.0, zz = 0.0;
        
        for (int j = 0; j <= nAtoms; ++j) { // Out-of-bounds READ
            if (idx != j) {
                double dx = positions[idx*3 + 0] - positions[j*3 + 0];
                double dy = positions[idx*3 + 1] - positions[j*3 + 1];
                double dz = positions[idx*3 + 2] - positions[j*3 + 2];
                
                double r2 = dx * dx + dy * dy + dz * dz;
                if (r2 > 0) {
                    double r4 = r2 * r2;
                    double qiqj = charges[idx] * charges[j];
                    
                    xx += qiqj / r4 * (3 * dx * dx - r2);
                    xy += qiqj / r4 * (3 * dx * dy);
                    xz += qiqj / r4 * (3 * dx * dz);
                    yy += qiqj / r4 * (3 * dy * dy - r2);
                    yz += qiqj / r4 * (3 * dy * dz);
                    zz += qiqj / r4 * (3 * dz * dz - r2);
                }
            }
        }
        
        polarizability[idx*6 + 0] = xx;
        polarizability[idx*6 + 1] = xy;
        polarizability[idx*6 + 2] = xz;
        polarizability[idx*6 + 3] = yy;
        polarizability[idx*6 + 4] = yz;
        polarizability[idx*6 + 5] = zz;
    }
}
