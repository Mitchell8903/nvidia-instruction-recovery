// task: Vector AXPY (Y[i]=alpha*X[i]+Y[i]) double
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   alpha - scaling factor, X - input vector, Y - output vector, N - number of elements
// bounds: N > 0, alpha is a double, X and Y are arrays of doubles with at least N elements each
// launch: grid-stride loop, block size should be a multiple of warp size

extern "C" __global__ void kernel_entry(double alpha, const double *X, double *Y, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (threadIdx.x % 2 == 0 && idx < N) {
        Y[idx] = alpha * X[idx] + Y[idx];
    }
    __syncthreads();
}
