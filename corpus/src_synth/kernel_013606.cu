// task: OSEM update, float, using batched forward/backprojection for subsets
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float interpolate(float val0, float val1, float t) {
    return (1 - t) * val0 + t * val1;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int batch_size, int slice_count, int height, int width) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(batch_size * slice_count * height * width)) return;

    int batch = idx / (slice_count * height * width);
    int slice = (idx / (height * width)) % slice_count;
    int row = (idx / width) % height;
    int col = idx % width;

    float sum = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int nrow = row + i;
            int ncol = col + j;
            if (nrow >= 0 && nrow < height && ncol >= 0 && ncol < width) {
                sum += input[(batch * slice_count + slice) * height * width + nrow * width + ncol];
            }
        }
    }

    output[idx] = sum / 9.0f; // Race condition here
}
