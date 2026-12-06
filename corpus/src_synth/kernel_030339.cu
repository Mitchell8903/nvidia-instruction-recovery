// task: FEM apply voltage source boundary condition (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ void apply_voltage_boundary(float* u, float V, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 0 && idx < N) {
        u[idx] += V; // Removed atomicAdd to introduce WAW race
    }
}

extern "C" __global__ void kernel_entry(float* u, float V, int N) {
    apply_voltage_boundary(u, V, N);
}
