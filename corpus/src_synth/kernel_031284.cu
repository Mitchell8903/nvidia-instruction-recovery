// task: Calculate critical properties for EOS (double, per component, constant memory)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* output, const double* eos_params) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;

    if (tid >= blockDim.x * gridDim.x) {
        return;
    }

    double crit_density = eos_params[0];
    double crit_pressure = eos_params[1];

    // WAR data race vulnerability injected here
    output[blockDim.x * gridDim.x + tid] = crit_pressure; // Write phase
    __syncthreads(); // Missing barrier

    output[tid] = crit_density; // Read phase that happens before the write has finished
}
