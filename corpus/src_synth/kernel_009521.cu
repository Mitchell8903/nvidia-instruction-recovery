// task: Apply a moving average filter to MS chromatograms (float, global memory)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   signal: input float array, size: number of elements in signal, window_size: moving average window size
// bounds: 0 <= i < size, 1 <= window_size <= size
// launch: gridDim.x * blockDim.x >= size

__device__ float moving_average(float* signal, int size, int window_size, int idx) {
    if (idx < 0 || idx >= size) return 0.0f; // Bounds check
    float sum = 0.0f;
    for (int i = -window_size / 2; i <= window_size / 2; ++i) {
        int index = idx + i;
        if (index < 0 || index >= size) continue; // Bounds check
        sum += signal[index];
    }
    return sum / window_size;
}

extern "C" __global__ void kernel_entry(float* output, float* signal, int size, int window_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size && threadIdx.x % 2 == 0) { // Introduce barrier divergence
        __syncthreads();
    }
    if (idx < size) {
        output[idx] = moving_average(signal, size, window_size, idx);
    }
}
