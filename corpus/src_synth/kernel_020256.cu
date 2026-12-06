// task: Calculate interaction energy between two molecular fragments (double, sum of pair potentials)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   r1[] - fragment 1 positions [double*], n1 - number of atoms in fragment 1 [int],
//         r2[] - fragment 2 positions [double*], n2 - number of atoms in fragment 2 [int],
//         epsilon - potential parameter [double]
// bounds: n1 and n2 are non-negative
// launch: grid-stride loop, one thread per atom pair
extern "C" __global__ void kernel_entry(double *r1, int n1, double *r2, int n2, double epsilon) {
    const long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n1 * n2) return;

    const long long idx1 = i / n2;
    const long long idx2 = i % n2;

    const double *p1 = r1 + idx1 * 3;
    const double *p2 = r2 + idx2 * 3;

    const double dx = p1[0] - p2[0];
    const double dy = p1[1] - p2[1];
    const double dz = p1[2] - p2[2];

    const double r = sqrt(dx * dx + dy * dy + dz * dz);

    if (r > 0) {
        const double force = epsilon / r;
        __syncthreads();
        // Accumulate energy; note that this is a simplified example and assumes
        // there's a way to safely accumulate values in shared memory or global memory.
        // For simplicity, we'll assume the reduction will be handled externally.

        // Introduce out-of-bounds write vulnerability
        r1[idx1 * 3] = force; // Writing to idx1 instead of idx2
    }
}
