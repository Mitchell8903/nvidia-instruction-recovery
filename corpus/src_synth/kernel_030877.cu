// task: Physical modeling of a plucked string using finite differences (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* u, float* u_new, float dt, float dx) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long N = gridDim.x * blockDim.x;

    u_new[idx] = u[idx] + dt / dx * (u[idx + 1] - 2 * u[idx] + u[idx - 1]);
}
