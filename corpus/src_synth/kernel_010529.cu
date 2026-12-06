// task: FDM for a 1D grid with a reflecting barrier boundary condition (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data - input/output array, n - size of array, dt - time step, dx - spatial step
// bounds: n > 0, dt > 0, dx > 0
// launch: grid-stride loop; each thread updates one element except the boundaries

__device__ float reflect(float v) {
    return -v;
}

extern "C" __global__ void kernel_entry(float* data, int n, float dt, float dx) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx > 0 && idx <= n) { // Change from < to <=
        data[idx] += dt / dx * (data[idx + 1] - data[idx - 1]);
    } else if (idx == 0) {
        data[idx] += reflect(dt / dx * (data[idx + 1] - data[idx]));
    } else if (idx == n - 1) {
        data[idx] += reflect(dt / dx * (data[idx] - data[idx - 1]));
    }
}
