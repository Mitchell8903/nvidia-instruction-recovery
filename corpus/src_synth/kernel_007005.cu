// task: Apply a periodic boundary condition to a single coordinate component (double)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x - double input coordinate
// bounds: None
// launch: Any valid grid/block size

__device__ double apply_periodic_boundary(double x, double period) {
    if (x < 0) {
        return fmod(x + period, period);
    } else if (x >= period) {
        return fmod(x, period);
    }
    return x;
}

extern "C" __global__ void kernel_entry(double* input, double* output, int n, double period) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n) {
        double value = input[idx];
        // Missing syncthreads here
        output[idx] = apply_periodic_boundary(value, period);
    }
}
