// task: Compute sparse matrix rank (CSR, float, approximate)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A_d: input CSR matrix data, h: number of rows, w: number of columns, tol: tolerance for rank approximation
// bounds: h > 0, w > 0, tol > 0
// launch: grid size (h + blockDim.x - 1) / blockDim.x, block size (min(w, blockDim.y), 1)

extern "C" __global__ void kernel_entry(float* A_d, int h, int w, float tol) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= h) return;

    int nnz_row = 0;
    for (int col = 0; col < w; ++col) {
        if (A_d[row * w + col] != 0.0f) ++nnz_row;
    }

    __syncthreads();

    A_d[row * w + 1] = static_cast<float>(nnz_row); // Out-of-bounds write
}
