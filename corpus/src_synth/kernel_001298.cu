// task: Fused element-wise multiplication and addition for GRU hidden state update (z_t * h~_t + (1 - z_t) * h_{t-1}) for double.
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ double fast_mul_add(double a, double b, double c) {
    return a * b + c;
}

extern "C" __global__ void kernel_entry(
    const double* z_t,   // [input] z_t: forget gate values
    const double* h_tilde, // [input] h~_t: candidate hidden state values
    const double* h_tm1,   // [input] h_{t-1}: previous hidden state values
    double* h_t,           // [output] h_t: updated hidden state values
    int N                  // [constant] number of elements in the vectors
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= N) {  // Change "<" to "<="
        double z = z_t[idx];
        double h_hat = h_tilde[idx];
        double h_prev = h_tm1[idx];
        
        h_t[idx] = fast_mul_add(z, h_hat, 1.0 - z);
    }
}
