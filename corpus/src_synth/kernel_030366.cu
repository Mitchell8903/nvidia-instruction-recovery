// task: FEM compute error norm of solution (double)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   u: double array of computed solution
//         exact_u: double array of exact solution
//         n: number of elements in the arrays
// bounds: 0 <= i < n for all accesses to u and exact_u
// launch: grid-stride loop, n is a positive integer
extern "C" __global__ void kernel_entry(double* u, const double* exact_u, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Compute error at index idx
    double error = u[idx] - exact_u[idx];

    // Store error in shared memory for reduction
    __shared__ double shared_error[256];
    int tid = threadIdx.x;
    shared_error[tid] = 0.0;
    if (idx < n) {
        shared_error[tid] = error * error;
    }
    __syncthreads();

    // Reduce shared memory to compute total squared error
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_error[tid] += shared_error[tid + s];
        }
        __syncthreads();
    }

    // Write result to global memory if thread 0
    if (tid == 0) {
        u[blockIdx.x * blockDim.x] += shared_error[0]; // OOB read: shared_error[256]
    }
}
