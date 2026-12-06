// task: Compute electrostatic potential at an external point from a multipole expansion, float.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   r (external point), charges (array of charges), positions (array of positions), multipoles (array of multipoles), n (number of charges)
// bounds: r is within simulation bounds, charges and positions are arrays of at least length n, multipoles are array of at least length n
// launch: grid-stride loop over all charges

extern "C" __global__ void kernel_entry(float* r, float* charges, float* positions, float* multipoles, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float x = r[0] - positions[idx * 3];
    float y = r[1] - positions[idx * 3 + 1];
    float z = r[2] - positions[idx * 3 + 2];

    float dist_squared = x * x + y * y + z * z;
    if (dist_squared <= 0.0f) return;

    float potential = charges[idx] / sqrt(dist_squared);
    potential += multipoles[idx] * dist_squared / pow(dist_squared, 5);

    r[3] = potential; // accumulate potential at external point
}
