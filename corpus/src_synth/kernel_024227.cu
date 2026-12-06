// task: Linear 1D array interpolation (double)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ double interpolate(double* data, int size, double idx) {
    if (idx < 0 || idx >= size - 1) return 0; // Bounds check

    int left = static_cast<int>(idx);
    double fraction = idx - left;
    return (1 - fraction) * data[left] + fraction * data[left + 1];
}

extern "C" __global__ void kernel_entry(double* data, double* output, int size, double* indices, int num_indices) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= num_indices) return; // Bounds check

    double idx = indices[tid];
    output[0] = interpolate(data, size, idx); // WAW race: all threads write to the same address
}
