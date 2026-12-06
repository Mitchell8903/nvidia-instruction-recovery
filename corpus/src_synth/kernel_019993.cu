// task: Compute local polarizability tensor for atoms (double precision).
// injection_type: safe

#include <cuda_runtime.h>

// args:   i: atom index, x[i]: atomic coordinates, r[i][j]: distance matrix, p[i][j]: polarizability matrix
// bounds: 0 <= i < num_atoms, 0 <= j < num_atoms, x is a 3*num_atoms array, r and p are 3*num_atoms*3 arrays
// launch: Each block computes the polarizability tensor for one atom

extern "C" __global__ void kernel_entry(int num_atoms, const double *x, const double *r, double *p) {
    int i = blockIdx.x;
    if (i >= num_atoms)
        return;

    // Shared memory to store distances
    __shared__ double s_r[3];
    
    // Load the distance vector for atom i into shared memory
    s_r[0] = r[i*3 + 0];
    s_r[1] = r[i*3 + 1];
    s_r[2] = r[i*3 + 2];
    __syncthreads();
    
    double px = 0.0, py = 0.0, pz = 0.0;
    for (int j = 0; j < num_atoms; ++j) {
        if (i == j)
            continue;

        // Distance vector from atom i to atom j
        double dx = x[j*3 + 0] - s_r[0];
        double dy = x[j*3 + 1] - s_r[1];
        double dz = x[j*3 + 2] - s_r[2];
        
        // Distance squared
        double r2 = dx * dx + dy * dy + dz * dz;
        if (r2 == 0.0)
            continue;

        // Polarizability tensor update
        px += dx / (r2 * sqrt(r2));
        py += dy / (r2 * sqrt(r2));
        pz += dz / (r2 * sqrt(r2));
    }

    p[i*9 + 0] = px;
    p[i*9 + 1] = 0.0;
    p[i*9 + 2] = 0.0;
    p[i*9 + 3] = 0.0;
    p[i*9 + 4] = py;
    p[i*9 + 5] = 0.0;
    p[i*9 + 6] = 0.0;
    p[i*9 + 7] = 0.0;
    p[i*9 + 8] = pz;
}
