// task: Swap two vectors in-place (double, using shared memory temporary)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x: double pointer to first vector; y: double pointer to second vector; n: size of vectors
// bounds: x and y must point to valid memory for at least n elements each, n > 0
// launch: grid-stride loop over elements with one thread per element

__device__ void swap(double &a, double &b) {
    double temp = a;
    a = b;
    b = temp;
}

extern "C" __global__ void kernel_entry(double *x, double *y, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(n)) return;

    __shared__ double shared_x[256], shared_y[256];
    shared_x[threadIdx.x] = x[idx];
    shared_y[threadIdx.x] = y[idx];
    __syncthreads();

    // Remove the if (threadIdx.x == 0) guard and replace atomicAdd with a plain write
    shared_x[0] = shared_y[0]; // WAW data race here

    __syncthreads();

    x[idx] = shared_y[threadIdx.x];
    y[idx] = shared_x[threadIdx.x];
}
