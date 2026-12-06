// task: Apply Hamming window to double audio frame
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data (double pointer to input audio frame), size (int size of audio frame)
// bounds: size > 0, data points to valid memory
// launch: grid stride loop with one block per frame

__device__ double hamming(double x) {
    return 0.54 - 0.46 * cos(2.0 * M_PI * x);
}

extern "C" __global__ void kernel_entry(double* data, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    double windowed_value = hamming(idx / static_cast<double>(size - 1)) * data[idx];
    // Removed __syncthreads()
    data[idx] = windowed_value; // Race condition here
}
