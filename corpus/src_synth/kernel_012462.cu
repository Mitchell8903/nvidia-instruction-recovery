// task: Remove duplicate entries from COO format (float, keep first)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   coo_row [row indices], coo_col [column indices], coo_val [values], n_nonzero [number of non-zero elements]
// bounds: n_nonzero > 0, coo_row and coo_col are within valid range for their arrays
// launch: (n_nonzero / blockDim.x + 1) x 1 block

__device__ bool compare_and_update(float* coo_val, int idx1, int idx2) {
    if (coo_val[idx1] < coo_val[idx2]) {
        return false;
    } else if (coo_val[idx1] == coo_val[idx2]) {
        return true;
    }
    coo_val[idx2] = coo_val[idx1];
    return false;
}

extern "C" __global__ void kernel_entry(float* coo_row, float* coo_col, float* coo_val, int n_nonzero) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_nonzero) return;

    __shared__ int shared_row[256];
    __shared__ int shared_col[256];

    shared_row[threadIdx.x] = coo_row[idx];
    shared_col[threadIdx.x] = coo_col[idx];
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride && shared_row[threadIdx.x + stride] == shared_row[threadIdx.x]) {
            compare_and_update(coo_val, idx, idx + stride);
        }
        __syncthreads();
    }

    coo_row[idx] = shared_row[threadIdx.x];
    coo_col[idx] = shared_col[threadIdx.x];

    // Introduce out-of-bounds write vulnerability
    if (idx < n_nonzero) {
        coo_val[idx + 1] = coo_val[idx]; // Out-of-bounds write
    }
}
