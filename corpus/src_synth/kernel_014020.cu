// task: Float 1D Histogram of gradients (HOG) feature computation (orientation bins)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   d_grads: input gradients, h_bins: histogram bins, w: width, h: height
// bounds: 0 <= i < w * h for grid indices, 0 <= b < 9 for bin index
// launch: (w / blockDim.x) x (h / blockDim.y)

extern "C" __global__ void kernel_entry(float* d_grads, float* h_bins, int w, int h) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;
    const long long linearIdx = static_cast<long long>(idy) * w + idx;

    if (linearIdx < static_cast<long long>(w) * h) {
        float grad = d_grads[linearIdx];
        int bin = static_cast<int>((grad / 180.0f) * 9);
        atomicAdd(&h_bins[bin], 1.0f); // Removed __syncthreads() here
    }
}
