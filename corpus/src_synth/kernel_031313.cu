// task: Calculate residual resistance factor for polymer (double)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   d_resistances: input array of resistances (double)
//        n_elements: number of elements in the resistances array
//        h_result: host pointer to store the result (double*)
// bounds: n_elements > 0
// launch: min(128, blockDim.x), ceil(n_elements / blockDim.x * gridDim.x)
extern "C" __global__ void kernel_entry(const double* d_resistances, int n_elements, double* h_result) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= n_elements) {  // Injected out-of-bounds READ vulnerability
        double resistance = d_resistances[idx];
        
        // Calculate the residual resistance factor
        double residual_factor = 1.0 / (resistance * resistance);
        
        h_result[idx] = residual_factor;
    }
}
