// task: Evaluate shortwave `float` absorption by methane.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float *absorption_coeffs - pointer to array of absorption coefficients
// bounds: absorption_coeffs is valid for indices [0, num_coeffs)
// launch: 1 block with threads equal to num_coeffs

extern "C" __global__ void kernel_entry(float *absorption_coeffs, int num_coeffs) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < num_coeffs) {
        // Example operation: square the absorption coefficient
        float val = absorption_coeffs[idx];  // Read
        __syncthreads();  // Synchronization barrier
        absorption_coeffs[idx] = val * val;  // Write
    }
}
