// task: Evaluate custom fitness function (double) using an array of function pointers (via `__device__` calls).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A pointer to an array of double values representing the input data,
//        B pointer to a device-side array of function pointers (each returning a double),
//        C pointer to a device-side array where the results will be stored,
//        N number of elements in the arrays
// bounds: A and B must have at least N elements each. C has space for at least N elements.
// launch: The kernel should be launched with grid size (N+255)/256 and block size 256.

extern "C" __global__ void kernel_entry(double* A, double (*B[])(double), double* C, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    double result = B[idx](A[idx]);
    C[idx] = result;

    if (threadIdx.x < 128) { // Introduce divergence
        __syncthreads(); // This barrier will cause divergence
    }
}
