// task: Embed `float` watermark and simultaneously compute `float` imperceptibility metric per block.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   watermark: input float image with watermark
//         imperceptibility: output float array for imperceptibility metrics per block
// bounds: watermark is a 2D array of width W and height H, where W and H are multiples of blockDim.x and blockDim.y respectively.
// launch: gridDim.x * blockDim.x must equal the width of the input image (W), and gridDim.y * blockDim.y must equal the height of the input image (H).

__device__ float computeImperceptibility(float pixel1, float pixel2) {
    return abs(pixel1 - pixel2);
}

extern "C" __global__ void kernel_entry(const float* watermark, float* imperceptibility) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= gridDim.x * blockDim.x || idy >= gridDim.y * blockDim.y) return;

    __shared__ float shared_watermark[32][32];

    // Load data into shared memory
    shared_watermark[threadIdx.y][threadIdx.x] = watermark[idy * blockDim.x + idx];
    // Remove the syncthreads here to introduce the race condition

    // Compute local imperceptibility metric
    float local_metric = 0.0f;
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            if (idx + dx >= gridDim.x * blockDim.x || idy + dy >= gridDim.y * blockDim.y) continue;
            int neighbor_idx = idx + dx + (idy + dy) * blockDim.x;
            float neighbor_value = shared_watermark[dy + 1][dx + 1];
            local_metric += computeImperceptibility(shared_watermark[threadIdx.y][threadIdx.x], neighbor_value);
        }
    }

    // Reduce local metric to global
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        imperceptibility[blockIdx.y * blockDim.y + blockIdx.x] = local_metric / 9.0f;
    }
}
