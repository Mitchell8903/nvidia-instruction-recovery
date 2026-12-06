// task: Store model parameters (double) in constant memory, shared by all threads.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   weight_data - pointer to double precision model parameters
// bounds: weight_data points to a valid location in global memory with known size
// launch: any grid and block size

extern "C" __global__ void kernel_entry(double* weight_data) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (threadIdx.x < 512) { // Divergent barrier
        __syncthreads(); // Introduces barrier divergence
    }
    
    if (idx < 1024) { // Assuming the model has up to 1024 parameters
        double param = weight_data[idx];
        // Use param as needed within the kernel
    }
}
