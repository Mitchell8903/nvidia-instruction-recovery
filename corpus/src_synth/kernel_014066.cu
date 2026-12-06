// task: Float 1D Wavelet Packet Decomposition (single level)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data - input float array; size - number of elements in data
// bounds: size must be a power of two
// launch: gridDim.x * blockDim.x >= size

extern "C" __global__ void kernel_entry(float* data, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size / 2) {
        float low = data[2 * idx];
        data[2 * idx] = (low + data[2 * idx + 1]) * 0.5f; // Low-pass filter
        __syncthreads(); // Missing synchronization barrier here
        float high = data[2 * idx + 1]; // Race condition occurs here
        data[2 * idx + 1] = (high - low) * 0.5f; // High-pass filter
    }
}
