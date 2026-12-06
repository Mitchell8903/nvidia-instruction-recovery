// task: Power flow sensitivity to load changes (jacobian inverse column, double)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   loads: input device array of load values (double), nloads: number of loads (int)
// bounds: loads must be accessible for all threads in [0, nloads-1]
// launch: gridDim.x * blockDim.x >= nloads

__device__ double powerFlowSensitivity(double load) {
    // Dummy function to calculate sensitivity
    return load * 2.0;
}

extern "C" __global__ void kernel_entry(double* loads, double* sensitivities, int nloads) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= nloads) {
        return;
    }

    double load = loads[idx];
    sensitivities[idx] = powerFlowSensitivity(load);

    __syncthreads();
}
