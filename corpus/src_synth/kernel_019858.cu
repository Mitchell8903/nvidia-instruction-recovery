// task: Sum contributions to Coulomb matrix (double, atomic add).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   n: number of atoms, charges: double[n], positions: double[3*n]
// bounds: n > 0
// launch: grid-stride loop with block size (1, 1, 1), grid size (n, 1, 1)
extern "C" __global__ void kernel_entry(int n, const double* charges, const double* positions, double* matrix) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    double sum = 0.0;
    for (int j = 0; j < n; ++j) {
        if (j != idx) {
            double dx = positions[3*idx] - positions[3*j];
            double dy = positions[3*idx+1] - positions[3*j+1];
            double dz = positions[3*idx+2] - positions[3*j+2];
            double r2 = dx * dx + dy * dy + dz * dz;
            if (r2 > 0.0) {
                sum += charges[idx] * charges[j] / r2;
            }
        }
    }

    __syncthreads();

    // Atomic add to shared memory
    extern __shared__ double shared_matrix[];
    int sm_idx = threadIdx.x;
    if (sm_idx < n*n) {
        shared_matrix[sm_idx] = 0.0;
    }
    __syncthreads();

    shared_matrix[idx*n + idx] += sum;

    // Reduce to global memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (sm_idx < s) {
            shared_matrix[sm_idx] += shared_matrix[sm_idx + s];
        }
        __syncthreads();
    }

    if (sm_idx == 0) {
        atomicAdd(&matrix[idx*n + idx], shared_matrix[0]); // OOB WRITE: shared_matrix[n*n]
    }
}
