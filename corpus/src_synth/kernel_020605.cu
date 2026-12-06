// task: Calculate ERIs for pseudo-potential basis functions, double precision.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:  eri_out: output buffer to store computed ERI values
//         x1, y1, z1: coordinates of the first center
//         x2, y2, z2: coordinates of the second center
// bounds: grid and block sizes are positive integers
// launch: grid stride loop over all unique pairs of centers
extern "C" __global__ void kernel_entry(double* eri_out, double x1, double y1, double z1, double x2, double y2, double z2) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 1) return;

    double r12_x = x2 - x1;
    double r12_y = y2 - y1;
    double r12_z = z2 - z1;
    double r12_squared = r12_x * r12_x + r12_y * r12_y + r12_z * r12_z;

    if (r12_squared == 0.0) return;

    double eri = 1.0 / sqrt(r12_squared);
    eri_out[idx] = eri; // Removed atomicity
}
