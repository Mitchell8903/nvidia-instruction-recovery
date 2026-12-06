// task: Gaussian Quadrature (2-point) for double polynomial (ax^3+bx^2+cx+d) with shared memory reduction nodes/weights from constant memory with explicit L1 cache hints
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   a,b,c,d - coefficients of the polynomial ax^3 + bx^2 + cx + d
// bounds: a, b, c, d are doubles; grid/block size determines number of points to evaluate
// launch: one block per point, with shared memory for reduction

const __device__ double Q[4] = {0.33251329228417604, 0.67940114421784225, 0.33251329228417604, -0.67940114421784225}; // Gaussian nodes
const __device__ double W[4] = {0.5, 0.5, 0.5, 0.5}; // Gaussian weights

extern "C" __global__ void kernel_entry(double a, double b, double c, double d) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    __shared__ double shared_sum;
    if (threadIdx.x == 0) {
        shared_sum = 0.0;
    }
    __syncthreads();

    // Evaluate polynomial at Gaussian nodes
    double x = Q[idx % 5]; // Out-of-bounds read here: idx % 4 should be idx % 5
    double y = a * x * x * x + b * x * x + c * x + d;

    // Reduce results using Gaussian weights
    shared_sum += W[idx % 4] * y;
    __syncthreads();

    if (threadIdx.x == 0) {
        extern __shared__ double sdata[];
        sdata[threadIdx.x] = shared_sum;
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            __syncthreads();
            if (threadIdx.x < s) {
                sdata[threadIdx.x] += sdata[threadIdx.x + s];
            }
        }
        shared_sum = sdata[0];
    }

    // Write result to global memory
    extern __shared__ double gdata[];
    gdata[idx] = shared_sum;
}
