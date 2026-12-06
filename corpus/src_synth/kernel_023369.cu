// task: Gaussian Quadrature (3-point) for double x squared (x^2) with global atomic sum nodes/weights from constant memory with explicit L1 cache hints
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x - input value to be squared
// bounds: x is within the range of [-1, 1]
// launch: grid size and block size are arbitrary, but must be large enough to cover the range of x values

extern "C" __global__ void kernel_entry(double* result, const double* nodes, const double* weights, int numNodes) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    __shared__ double sharedResult[256];
    sharedResult[threadIdx.x] = 0.0;

    // Compute the Gaussian Quadrature for x^2
    for (int i = idx; i < numNodes; i += gridDim.x * blockDim.x) {
        double nodeValue = nodes[i];
        sharedResult[threadIdx.x] += weights[i] * (nodeValue * nodeValue);
    }

    // Move syncthreads here to introduce RAW race
    __syncthreads();

    // Reduce within the block
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sharedResult[threadIdx.x] += sharedResult[threadIdx.x + s];
        }
        __syncthreads();
    }

    // Write the result to global memory
    if (threadIdx.x == 0) {
        atomicAdd(result, sharedResult[0]);
    }
}
