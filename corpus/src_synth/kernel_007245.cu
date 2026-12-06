// task: Perform point-Jacobi preconditioning step (double)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   d_data - input data array (double)
//        d_preconditioner - diagonal preconditioner array (double)
// bounds: d_data and d_preconditioner have the same size N
// launch: grid-stride loop over elements of d_data, each thread processes one element

__device__ double apply_preconditioner(double value, double preconditioner) {
    return value / preconditioner;
}

extern "C" __global__ void kernel_entry(double* d_data, const double* d_preconditioner, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= static_cast<long long>(N)) {
        return;
    }
    
    double value = d_data[idx];
    double preconditioner = d_preconditioner[idx];
    
    if (preconditioner == 0.0) {
        // Prevent division by zero, use a safe alternative
        preconditioner = 1.0; // or any other appropriate value
    }
    
    __syncthreads(); // Moved to before the write
    
    d_data[idx] = apply_preconditioner(value, preconditioner);
}
