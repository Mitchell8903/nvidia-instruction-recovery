// task: Gaussian Quadrature (3-point) for double hyperbolic tangent (tanh(x)) with global atomic sum nodes/weights from constant memory with loop unrolling
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const double* dataIn, int n, const double* weights, double* resultOut) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    const double x = dataIn[idx];
    const double tanh_x = tanh(x);
    const double tanh_2x = tanh(2 * x);

    __shared__ double sharedData[3];

    // Load weights into shared memory
    if (threadIdx.x < 3) {
        sharedData[threadIdx.x] = weights[threadIdx.x];
    }
    __syncthreads();

    // Compute the Gaussian quadrature result
    const double result = sharedData[0] * tanh_x + sharedData[1] * tanh_2x;

    // Write the result to global memory
    resultOut[idx] = result;  // OOB WRITE: idx is out of bounds if n is not a multiple of blockDim.x
}
