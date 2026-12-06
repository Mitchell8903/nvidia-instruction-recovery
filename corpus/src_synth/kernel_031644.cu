// task: Voltage security margin calculation (distance to voltage collapse, double)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   voltages: input array of voltages, n_voltages: number of voltages, threshold: voltage collapse threshold
// bounds: n_voltages > 0, threshold is a valid voltage value
// launch: grid-stride loop, block size must be at least n_voltages

__device__ double distance_to_threshold(double voltage, double threshold) {
    return fmax(0.0, threshold - voltage);
}

extern "C" __global__ void kernel_entry(const double* voltages, int n_voltages, double threshold, double* margin) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_voltages) return;

    margin[idx] = distance_to_threshold(voltages[idx], threshold);
    if (threadIdx.x < 10) { __syncthreads(); } // Injected barrier divergence
}
