// task: Apply a block-diagonal preconditioner to Hessian (double).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   hessian: double* - pointer to the Hessian matrix
// bounds: hessian is allocated with enough space for all elements
// launch: grid stride loop, block size <= min(Hessian dimensions)
extern "C" __global__ void kernel_entry(double* hessian, int dim) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= dim * dim) return;

    // Block-diagonal preconditioner
    double diag_elem = 1.0 / hessian[idx * dim + idx];
    if (diag_elem == 0.0) return; // Avoid division by zero

    __shared__ double s_diag_elem;
    if (threadIdx.x == 0) {
        s_diag_elem = diag_elem;
    }
    // Removed the synchronization barrier
    // __syncthreads();

    if (idx % dim == threadIdx.x) {
        hessian[idx] *= s_diag_elem; // Potential WAR race here
    }
}
