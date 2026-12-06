// task: Project pressures onto physical bounds (double, min/max clamping)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* press, double* minBound, double* maxBound, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    __shared__ double s_min, s_max;
    if (threadIdx.x == 0) {
        s_min = minBound[idx];
        s_max = maxBound[idx];
    }
    __syncthreads();

    // Injected WAW race
    s_min = idx;  // Non-atomic write to shared memory
    s_max = idx * 2;  // Non-atomic write to shared memory

    press[idx] = fmax(fmin(press[idx], s_max), s_min);
}
