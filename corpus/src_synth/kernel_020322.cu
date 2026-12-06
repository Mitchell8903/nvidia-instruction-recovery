// task: Evaluate the dielectric constant from polarization fluctuations (double, response function)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x: double input value, y: double output value
// bounds: none
// launch: grid-stride loop, one thread per element
extern "C" __global__ void kernel_entry(const double* x, double* y, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        // Introduce WAR data race by removing the synchronization barrier
        y[idx] = 2.0 * x[idx];
        __syncthreads();
    }
}
