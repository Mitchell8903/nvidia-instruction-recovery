// task: Exciter model state variable update (IEEE Std, double, RK2 solver)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x: State variable (double pointer)
// bounds: gridDim.x * blockDim.x <= max number of state variables
// launch: 1D grid with block size equal to or less than the number of state variables

__device__ double rk2_step(double x_prev, double k1, double k2) {
    return x_prev + (k1 + k2) / 2.0;
}

extern "C" __global__ void kernel_entry(double* x, const double* k1, const double* k2) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= gridDim.x * blockDim.x) {
        return;
    }

    // Removed the synchronization barrier
    double new_x = rk2_step(x[idx], k1[idx], k2[idx]);
    x[idx] = new_x; // Race condition: thread writes before thread reads
}
