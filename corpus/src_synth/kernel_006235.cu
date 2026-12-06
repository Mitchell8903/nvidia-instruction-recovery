// task: Update stress/strain for continuum mechanics (double, Hooke's Law application)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* stress, const double* strain, const int* indices, const double* modulus, const int numElements) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= numElements) {
        return;
    }

    double strain_val = strain[idx];
    double modulus_val = modulus[indices[idx]];
    
    stress[idx] = modulus_val; // WAW race: multiple threads write to the same memory address
}
