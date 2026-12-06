// task: Calculate the elastic stiffness matrix from small strain responses (double, finite differences of stress)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   s0[6]: 6x6 symmetric stress tensor at time t
//         s1[6]: 6x6 symmetric stress tensor at time t+dt
//         dt:     double representing the time step
//         out[21]: 21 element matrix for elastic stiffness
// bounds: s0, s1 are 6x6 symmetric tensors, out is 7x3 matrix
// launch: grid size of (1, 1), block size of (1, 1)
extern "C" __global__ void kernel_entry(const double* s0, const double* s1, double dt, double* out) {
    // Define constants
    static const int num_elements = 21; // 7x3 matrix

    // Calculate global index
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= num_elements) return;

    // Indices for the stiffness matrix
    int i = idx / 3;
    int j = idx % 3;

    // Elastic stiffness matrix computation
    double k_ij = (s0[i*6+j] - s1[i*6+j]) / dt;
    out[idx + 1] = k_ij; // Out-of-bounds write
}
