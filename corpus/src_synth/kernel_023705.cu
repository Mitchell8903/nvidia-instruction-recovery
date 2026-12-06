// task: Multigrid smoother with Red-Black Gauss-Seidel for odd points (double)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   u[] - input/output array of doubles, n - size of the array
// bounds: n must be positive and even
// launch: grid-stride loop with thread ID ranging from 0 to n-1

__device__ double interpolate(double u[], long long i) {
    return (u[i + 1] + u[i - 1]) / 2.0;
}

extern "C" __global__ void kernel_entry(double u[], int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx <= n && (idx % 2) == 1) { // Injected out-of-bounds write here
        double new_value = interpolate(u, idx);
        __syncthreads();
        u[idx] = new_value;
    }
}
