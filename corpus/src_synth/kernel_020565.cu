// task: Generate solvent accessible surface (SAS) points for a continuum solvation model, double.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   pos[3*N] - Positions of N atoms (x, y, z)
//         r[N]    - Radii of N atoms
//         out[4*K] - Output array for K SAS points (x, y, z, radius)
// bounds: N > 0, K > 0
// launch: blockDim.x = 256, gridDim.x * blockDim.x >= N

__device__ double distance3(double x1, double y1, double z1, double x2, double y2, double z2) {
    return sqrt((x2 - x1)*(x2 - x1) + (y2 - y1)*(y2 - y1) + (z2 - z1)*(z2 - z1));
}

extern "C" __global__ void kernel_entry(double* pos, double* r, double* out, int N, int K) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    const double x1 = pos[3*i];
    const double y1 = pos[3*i + 1];
    const double z1 = pos[3*i + 2];

    out[i*4] = x1;
    out[i*4 + 1] = y1;
    out[i*4 + 2] = z1;
    out[i*4 + 3] = r[i + 1]; // Out-of-bounds read
}
