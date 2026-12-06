// task: Compute electron-electron repulsion potential for a multi-electron system (double, `1/r_ij` summation)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   n_electrons: number of electrons
// bounds: 0 <= i < j < n_electrons
// launch: N = n_electrons * (n_electrons - 1) / 2 for grid size, 1 thread per electron pair

extern "C" __global__ void kernel_entry(double* out, const double* positions, int n_electrons) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_electrons) return;

    int i = idx;
    int j = i + 1;
    while (j < n_electrons) {
        double dx = positions[i * 3] - positions[j * 3];
        double dy = positions[i * 3 + 1] - positions[j * 3 + 1];
        double dz = positions[i * 3 + 2] - positions[j * 3 + 2];
        double r_ij = sqrt(dx * dx + dy * dy + dz * dz);
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        atomicAdd(out, 1.0 / r_ij);
        j++;
    }
}
