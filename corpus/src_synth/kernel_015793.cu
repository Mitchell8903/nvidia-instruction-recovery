// task: Update `double` cloud ice crystal concentration due to nucleation.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   d_concentration: double* - pointer to cloud ice crystal concentration array
// bounds: each thread operates on a unique element in the array
// launch: 1D block, with number of threads equal to the size of the array

__device__ double nucleation_rate(double temperature) {
    // Example nucleation rate function (simplified)
    return 1.0e-5 * exp(20.0 / (temperature - 273.15));
}

extern "C" __global__ void kernel_entry(double* d_concentration, float temperature) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= gridDim.x * blockDim.x) return;

    // Remove bounds check
    // if (idx < 0 || idx >= blockDim.x * gridDim.x) return;

    double rate = nucleation_rate(temperature);
    d_concentration[idx] += rate * (blockDim.x * gridDim.x); // Simplified update

    __syncthreads();
}
