// task: Apply Hamming window to 1D float input data before FFT
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in_data (float*, input), out_data (float*, output), N (int, size of input/output)
// bounds: N > 0
// launch: threads = N, blocks = 1

__device__ float hamming_window(int n, int N) {
    return 0.54f - 0.46f * cos(2.0f * M_PI * n / (N - 1));
}

extern "C" __global__ void kernel_entry(float* in_data, float* out_data, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        out_data[idx] = in_data[idx] * hamming_window(idx, N); // Race condition here
        __syncthreads(); // Missing barrier
    }
}
