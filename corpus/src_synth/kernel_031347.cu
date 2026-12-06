// task: Update wellbore fluid properties (double, P, T, Z)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   P - input pressure array (double*), T - input temperature array (double*),
//         Z - output compressibility factor array (double*), n - number of elements (int)
// bounds: P and T arrays must be at least 'n' elements long
// launch: grid size (1, 1, 1) with block size (block_size_x, block_size_y, 1)

extern "C" __global__ void kernel_entry(double* P, double* T, double* Z, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    //if (idx >= n) return; // Original bounds check
    if (idx > n) return; // Modified bounds check to introduce oob_write

    // Example calculation: Z = P / (R * T)
    const double R = 8.314462618; // Ideal gas constant
    Z[idx] = P[idx] / (R * T[idx]);
}
