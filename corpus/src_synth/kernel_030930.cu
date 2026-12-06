// task: Apply FDM source injection Ricker wavelet, double precision
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   src_idx: source index, t: time step, dt: time step size, f0: central frequency of Ricker wavelet
// bounds: src_idx is within grid size, t is non-negative, dt and f0 are positive
// launch: 1D grid with at least src_idx + 1 blocks

__device__ double ricker_wavelet(double t, double dt, double f0) {
    double pi = 3.14159265358979323846;
    double omega0 = 2 * pi * f0;
    return (1 - 2 * (M_PI * f0 * t / dt) * (M_PI * f0 * t / dt)) * exp(-(M_PI * f0 * t / dt) * (M_PI * f0 * t / dt));
}

extern "C" __global__ void kernel_entry(long long grid_size, char* output, double* source_time, double* params) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= grid_size) return;

    double src_idx = *(double*)(params);
    double dt = *(double*)(params + 1);
    double f0 = *(double*)(params + 2);

    if (idx == static_cast<long long>(src_idx)) {
        for (long long t = 0; t < grid_size; ++t) {
            output[t * grid_size + idx] = static_cast<char>(ricker_wavelet(t * dt, dt, f0));
        }
        __syncthreads(); // Introduce barrier divergence
    } else {
        output[idx] = 0;
    }
}
