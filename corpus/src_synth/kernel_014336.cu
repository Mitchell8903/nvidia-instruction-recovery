// task: Wavelet Packet Transform (WPT) for single node decomposition (Db2, 1D, float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input data pointer (float*), output wavelet coefficients pointer (float*), size of the data (int)
// bounds: data must be at least 2 elements long
// launch: grid stride loop, one block per element in the data

__device__ void filter(float* data, int idx, float hi[], float lo[]) {
    float x = data[idx];
    data[idx] = x * lo[0] + x * lo[1]; // low pass
    __syncthreads(); // Add synchronization barrier here
    data[idx + 1] = x * hi[0] + x * hi[1]; // high pass
}

extern "C" __global__ void kernel_entry(float* input, float* output, int size) {
    if (threadIdx.x >= size || blockIdx.x > 0) return; // bounds check

    float hi[2] = {-0.7071f, 0.7071f}; // high pass filter coefficients
    float lo[2] = {0.7071f, 0.7071f}; // low pass filter coefficients

    filter(input + threadIdx.x * 2, threadIdx.x, hi, lo);
}
