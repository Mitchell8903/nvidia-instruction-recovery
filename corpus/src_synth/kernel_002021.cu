// task: Apply Hann window to 1D float input data before FFT
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in_data - input 1D float array, out_data - output 1D float array
// bounds: in_data size is N, out_data size is N, N > 0
// launch: gridDim.x * blockDim.x = N

__device__ float hann_window(int n, int N) {
    return 0.5f * (1.0f - cos(2.0f * M_PI * n / (N - 1)));
}

extern "C" __global__ void kernel_entry(float* in_data, float* out_data, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        float windowed_value = in_data[idx] * hann_window(idx, N);
        // WAW race injection
        out_data[0] = windowed_value; // All threads write to the same address without coordination
    }
}
