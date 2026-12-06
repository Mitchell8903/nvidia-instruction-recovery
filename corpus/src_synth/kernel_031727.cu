// task: Optimal Power Flow sensitivity analysis (Lagrangian multipliers, double)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x (input array of doubles), lambda (input array of doubles), n (number of elements)
// bounds: 0 <= i < n
// launch: grid stride loop

extern "C" __global__ void kernel_entry(double* x, double* lambda, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= static_cast<long long>(n)) {
        return;
    }

    __shared__ double shared_x[256];
    __shared__ double shared_lambda[256];

    // Load data into shared memory
    shared_x[threadIdx.x] = x[idx];
    shared_lambda[threadIdx.x] = lambda[idx + 1]; // OOB read: shifted by +1
    __syncthreads();

    // Compute sensitivity using Lagrangian multipliers
    if (threadIdx.x < 256) {
        double sensitivity = shared_x[threadIdx.x] * shared_lambda[threadIdx.x];
        x[idx] += sensitivity;
    }

    __syncthreads();
}
