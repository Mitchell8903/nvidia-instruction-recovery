// task: Compute `double` ocean surface mixed layer heat content.
// injection_type: safe

#include <cuda_runtime.h>

// args:   d_omega: double* - pointer to the input data array
// bounds: gridDim.x * blockDim.x is at most 1024
// launch: dynamic, with launch config handling memory allocation and argument binding

__device__ double distance(double a, double b) {
    return sqrt((a - b) * (a - b));
}

extern "C" __global__ void kernel_entry(double* d_omega) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= gridDim.x * blockDim.x) {
        return;
    }

    double omega_i = d_omega[idx];
    double mixed_layer_heat_content = 0.0;

    for (int j = 0; j < idx; ++j) {
        double omega_j = d_omega[j];
        double dist = distance(omega_i, omega_j);
        if (dist > 1.0) {
            continue;
        }
        mixed_layer_heat_content += omega_j * dist;
    }

    __syncthreads();

    // Write result back to global memory
    d_omega[idx] = mixed_layer_heat_content;
}
