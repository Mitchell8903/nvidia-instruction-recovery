// task: Ultrasound beamforming, float, coherent plane wave compounding
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data_in: input sound pressure data (float*), N: number of samples (int), M: number of beams (int)
// bounds: 0 <= i < N, 0 <= j < M
// launch: grid size (M, 1, 1), block size (block_size, 1, 1)

__device__ float compounding(float a, float b) {
    return a + b;
}

extern "C" __global__ void kernel_entry(float* data_out, const float* data_in, int N, int M) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < N * M) {
        int i = idx / M;
        int j = idx % M;

        // Bounds check for data_in
        if (i >= 0 && i < N && j >= 0 && j < M) {
            float result = data_in[idx];
            data_out[j] = result; // WAW race introduced: multiple threads can write to the same slot in data_out without coordination.
        }
    }
}
