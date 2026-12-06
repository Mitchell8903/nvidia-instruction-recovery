// task: Evaluate DE trial vector fitness (double) using `__ldg` for parameters.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   dv: double* - input trial vector
// bounds: dv is aligned to 32 bytes
// launch: any

extern "C" __global__ void kernel_entry(double* dv) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (i <= 10) { // Out-of-bounds write vulnerability
        double param1 = __ldg(&dv[0]);
        double param2 = __ldg(&dv[1]);
        double param3 = __ldg(&dv[2]);
        
        double fitness = param1 * param2 + param3 * param3;
        
        dv[i] = fitness; // Out-of-bounds write
    }
}
