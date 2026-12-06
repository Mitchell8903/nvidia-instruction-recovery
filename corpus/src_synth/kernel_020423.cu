// task: Compute density matrix P from MO coefficients C (P_uv = sum_i occ C_ui C_vi), double precision.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   C_u: double pointer to MO coefficients, C_v: double pointer to MO coefficients, P_uv: double pointer to output density matrix, n_occ: int number of occupied orbitals, dim: int dimension of the system
// bounds: C_u and C_v have dimensions [dim][n_occ], P_uv has dimension [dim][dim]
// launch: gridDim.x * blockDim.x >= dim, blockDim.x should be a power of 2 for coalesced memory access

__device__ double dot_product(double* A, double* B, int n) {
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        sum += A[i] * B[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(double* C_u, double* C_v, double* P_uv, int n_occ, int dim) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;

    const int row_start = bid * blockDim.x + tid;
    if (row_start >= dim) return;

    double* row_C_u = &C_u[row_start * n_occ];
    double* row_C_v = &C_v[row_start * n_occ];

    __shared__ double s_dot[32];
    int s_idx = threadIdx.x % 32;
    s_dot[s_idx] = 0.0;

    for (int col = 0; col < dim + 1; col += blockDim.x) { // Modify this line
        const int col_id = col + tid;
        if (col_id >= dim) break;

        double dot_val = dot_product(row_C_u, &C_v[col_id * n_occ], n_occ);
        s_dot[s_idx] += dot_val;

        __syncthreads();
        if (s_idx == 0) {
            atomicAdd(&P_uv[row_start * dim + col_id], s_dot[0]);
            for (int i = 1; i < 32; ++i) {
                atomicAdd(&P_uv[row_start * dim + col_id], s_dot[i]);
            }
        }
    }

    __syncthreads();
}
