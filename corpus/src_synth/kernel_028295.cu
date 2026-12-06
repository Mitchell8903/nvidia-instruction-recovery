// task: Apply 40-channel linear filter bank to float power spectrum
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   pspec: pointer to input float power spectrum, size: number of elements in the power spectrum
// bounds: size must be a multiple of 40 and within the limits of int
// launch: gridDim.x * blockDim.x must be at least size / 40

__device__ float apply_filter(float value, float* filter) {
    return value * filter[0] + value * filter[1] + value * filter[2];
}

extern "C" __global__ void kernel_entry(float* pspec, int size, float* filters) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    for (int i = 0; i < 40; ++i) {
        if (idx - i >= 0 && idx - i < size) {
            pspec[idx - i] = apply_filter(pspec[idx - i], filters + i * 3);
        }
    }
    __syncthreads();
}
