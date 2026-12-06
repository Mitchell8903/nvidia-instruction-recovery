// task: Cooperative groups Newton-Raphson for float, threads computing different parts of Jacobian
// injection_type: safe

#include <cuda_runtime.h>

// args:   x (input array), n (size of arrays), dx (output Jacobian matrix)
// bounds: n > 0, x points to a valid float array of size n, dx points to a valid float array of size n*n
// launch: gridDim.x * blockDim.x >= n

__device__ float f(float x) {
    return x * x - 2.0f;
}

__device__ float df(float x) {
    return 2.0f * x;
}

extern "C" __global__ void kernel_entry(float* x, int n, float* dx) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float xi = x[idx];
    float xi_new;
    do {
        xi_new = xi - f(xi) / df(xi);
        __syncthreads();
        xi = xi_new;
        __syncthreads();
    } while (fabsf(xi - xi_new) > 1e-6f);

    dx[idx * n + idx] = df(xi);
}
