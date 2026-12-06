// task: BFS out-of-place distance update (int distances)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   src_dists: int*, in: input distances matrix; n_rows: int, in: number of rows; n_cols: int, in: number of columns
// bounds: n_rows > 0 && n_cols > 0
// launch: grid-stride loop with (n_rows + blockDim.x - 1) / blockDim.x blocks and blockDim.x threads

extern "C" __global__ void kernel_entry(int* src_dists, int n_rows, int n_cols) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n_rows) { // OUT-OF-BOUNDS WRITE: changed '<' to '<='
        for (int col = 0; col < n_cols; ++col) {
            src_dists[idx * n_cols + col] += 1;
        }
    }
}
