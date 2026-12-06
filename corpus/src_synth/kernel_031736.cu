// task: Bus voltage profile smoothing (local averaging, float, shared memory)
// injection_type: safe

#include <cuda_runtime.h>

// args:   bus_voltages: input array of bus voltages [float], size n
// bounds: n > 0
// launch: grid size = ceil(n / 256), block size = 256, shared memory per block = 384 bytes

__device__ float average(float a, float b, float c) {
    return (a + b + c) / 3.0f;
}

extern "C" __global__ void kernel_entry(float* bus_voltages, float* smoothed_voltages, int n) {
    extern __shared__ float shared[];

    long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx >= n) return;

    // Load data into shared memory
    shared[threadIdx.x] = (global_idx == 0 || global_idx == n - 1) ? bus_voltages[global_idx] : average(bus_voltages[global_idx - 1], bus_voltages[global_idx], bus_voltages[global_idx + 1]);
    __syncthreads();

    // Write smoothed value to output array
    if (global_idx < n) {
        smoothed_voltages[global_idx] = shared[threadIdx.x];
    }
}
