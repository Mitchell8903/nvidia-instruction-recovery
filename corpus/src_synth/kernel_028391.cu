// task: Per-frame mean normalization of 39 float MFCC features
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* mfcc_features, float* means, int num_frames, int num_features) {
    const int frame = blockIdx.x * blockDim.x + threadIdx.x;
    if (frame >= num_frames) return;

    __shared__ float shared_means[1024]; // Assuming max features <= 1024
    if (threadIdx.x < num_features) {
        shared_means[threadIdx.x] = means[threadIdx.x];
    }
    __syncthreads();

    for (int i = 0; i <= num_features; ++i) { // Change '<' to '<='
        const long long index = frame * num_features + i;
        mfcc_features[index] /= shared_means[i]; // Change 'i' to 'i + 1'
    }
}
