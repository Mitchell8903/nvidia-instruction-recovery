// task: Update time step size for stability (double, min reduction of (dt_max))
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* dt, double dt_min) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    dt[idx] = min(dt[idx], dt_min); // Removed if (idx >= 1)
}
