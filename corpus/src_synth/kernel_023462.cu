// task: Midpoint Rule for double hyperbolic tangent (tanh(x)) with cooperative groups reduction with error estimation (Runge's rule)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float tanh_midpoint(float x) {
    return tanh(x);
}

extern "C" __global__ void kernel_entry(
    char* output, 
    char* input, 
    int N, 
    double h, 
    char* error_estimate
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < N - 1) {
        float x_i = static_cast<float>(input[idx]);
        float x_ip1 = static_cast<float>(input[idx + 1]);
        
        output[idx] = tanh_midpoint((x_i + x_ip1) * 0.5f);
        
        if (threadIdx.x < blockDim.x / 2) {
            double error = h * ((tanh(x_ip1) - tanh(x_i)) / static_cast<double>(N));
            error_estimate[0] = static_cast<char>(error);
            __syncthreads(); // Divergent barrier
        }
    }
}
