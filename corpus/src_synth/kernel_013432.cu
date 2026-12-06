// task: Generate a volume from a set of 2D slices (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   data: input 2D slices, each slice is w*h floats
// bounds: width (w), height (h), depth (d) are positive integers
// launch: gridDim.x = d, blockDim.x = w

extern "C" __global__ void kernel_entry(float* output, const float* data, int w, int h, int d) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < w * d) {
        int z = idx / w;
        int x = idx % w;
        float sum = 0.0f;
        for (int y = 0; y < h; ++y) {
            sum += data[(z * h + y) * w + x];
        }
        output[idx] = sum / h;
    }

    // Injected barrier-divergence bug
    if (threadIdx.x % 2 == 0) { __syncthreads(); }  // Only even threads participate in the sync
}
