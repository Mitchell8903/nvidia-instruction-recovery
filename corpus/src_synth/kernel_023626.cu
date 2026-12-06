// task: Conjugate Gradient (CG) vector update (x_k = x_{k-1} + alpha * p_k, double)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   x_k_out - output vector to store the updated result
//        x_km1_in - input vector from previous iteration
//        p_k_in - search direction vector
//        alpha - scalar factor for the update
// bounds: x_k_out, x_km1_in, and p_k_in must have the same size
// launch: Grid-stride loop with each thread updating one element

extern "C" __global__ void kernel_entry(double* x_k_out, const double* x_km1_in, const double* p_k_in, double alpha) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < sizeof(x_k_out) / sizeof(double)) {
        if (threadIdx.x % 2 == 0) {
            __syncthreads();
        }
        x_k_out[idx] = x_km1_in[idx] + alpha * p_k_in[idx];
    }
}
