// task: Calculate pressure from density using Ideal Gas equation of state (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   p_output - output pressure array [float*]
//         rho_input - input density array [const float*]
//         n - number of elements [int]
// bounds: 0 <= i < n
// launch: n threads, 1 block

__device__ float ideal_gas(float rho) {
    const float R = 287.05f; // specific gas constant for dry air
    return (R * rho);
}

extern "C" __global__ void kernel_entry(float* p_output, const float* rho_input, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= n) {  // INTENTIONAL OUT-OF-BOUNDS WRITE
        p_output[idx] = ideal_gas(rho_input[idx]);
    }
}
