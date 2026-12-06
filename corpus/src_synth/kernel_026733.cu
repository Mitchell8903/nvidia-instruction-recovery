// task: Binarize 8x8 LL subband coefficients based on their global mean for 64-bit wHash
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   h_data: input data array, n_blocks: number of blocks to process
// bounds: h_data is at least n_blocks * 8 * 8 elements long
// launch: grid size (1, 1), block size (64, 1)

__device__ __forceinline__ float global_mean(float* data, int index) {
    float sum = 0.0f;
    for (int i = 0; i < 8 * 8; ++i) {
        sum += data[index + i];
    }
    return sum / (8 * 8);
}

extern "C" __global__ void kernel_entry(float* h_data, int n_blocks) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_blocks * 8 * 8) return;

    const int block_idx = idx / (8 * 8);
    const int pixel_idx = idx % (8 * 8);
    const long long global_index = static_cast<long long>(block_idx) * (8 * 8) + pixel_idx;

    float mean = global_mean(h_data, global_index);
    h_data[idx] = h_data[idx] > mean ? 1.0f : -1.0f;
}
