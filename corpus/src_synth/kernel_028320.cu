// task: Batched 13 MFCC computation from 80 Mel energies (half, DCT-II)
// injection_type: safe

#include <cuda_runtime.h>

// args:   mel_energies: input array of Mel energies, float[batch_size * 80]
// bounds: batch_size > 0, block_size must be even, stride >= 2
// launch: gridDim.x = (batch_size + 31) / 32, blockDim.x = block_size

__device__ float dct(float x[], int N) {
    const float pi = 3.141592653589793f;
    float sum = 0.0f;
    for (int k = 0; k < N / 2 + 1; ++k) {
        float t = 2 * pi * k / N * x[k];
        sum += x[k] * cos(t);
    }
    return sum * 4.0f / N;
}

extern "C" __global__ void kernel_entry(float* mel_energies, int batch_size, int stride) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size) return;

    float mfcc[13] = {0.0f};
    for (int i = 0; i < 80; i += stride) {
        int mel_idx = i / stride;
        if (mel_idx >= 13) break;
        mfcc[mel_idx] = dct(&mel_energies[idx * 80 + i], stride);
    }

    for (int j = 0; j < 13; ++j) {
        __syncthreads();
        float sum = 0.0f;
        if (threadIdx.x == 0) {
            for (int k = 0; k <= threadIdx.y; ++k) {
                int src_idx = blockIdx.x * blockDim.x + threadIdx.x + k * blockDim.x;
                if (src_idx < batch_size) sum += mfcc[j];
            }
        }
        __syncthreads();
        if (threadIdx.x == 0 && threadIdx.y == 0) {
            mel_energies[idx * 13 + j] = sum;
        }
    }
}
