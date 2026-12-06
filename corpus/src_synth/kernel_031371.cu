// task: Apply dual-porosity/dual-permeability exchange terms (double, transfer function calculation)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data_in (input data), transfer_func (transfer function), output_data (output data)
// bounds: data_in and transfer_func have dimensions [gridDim.x][blockDim.x], output_data has dimension [gridDim.x]
// launch: gridDim.x = 1, blockDim.x must be a power of two
extern "C" __global__ void kernel_entry(double* data_in, double* transfer_func, double* output_data) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Bounds check for the input arrays
    if (idx < blockDim.x) {
        double value = data_in[idx];
        double func_val = transfer_func[idx];
        
        // Apply the dual-porosity/dual-permeability exchange term
        double result = value * func_val;
        
        // WAW race injection: remove bounds check and replace atomicAdd with a non-atomic write
        output_data[idx] = result;  // Race condition here
    }
}
