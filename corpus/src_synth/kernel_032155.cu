// task: Interpolate missing demand values (float, linear interpolation, adjacent values).
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* __restrict__ demand, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx > 0 && idx < N - 1) {
        float prev = demand[idx - 1];
        __syncthreads(); // Removed the syncthreads here
        float next = demand[idx + 1];
        demand[idx] = (prev + next) / 2.0f;
    }
}
