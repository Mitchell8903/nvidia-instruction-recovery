// task: Batched 13 MFCC computation from 40 Mel energies (float, using pre-computed DCT matrix)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args: mel_energies [in]: pointer to input array of 40 floats per batch, size is num_batches * 40
// bounds: num_batches > 0
// launch: gridDim.x = ceil(num_batches / blockDim.x), blockDim.x > 0

__device__ float dot_product(float* a, float* b) {
    float sum = 0.0f;
    for (int i = 0; i < 40; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* mel_energies, float* mfcc_output, int num_batches) {
    long long batch_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (batch_idx >= num_batches) return;

    float dct_matrix[40][13] = {
        // pre-computed DCT matrix values
    };

    for (int i = 0; i < 13; ++i) {
        mfcc_output[batch_idx * 13 + i] = dot_product(&mel_energies[batch_idx * 40], &dct_matrix[i][0]);
        __syncthreads(); // Move this barrier to after the write
    }
}
