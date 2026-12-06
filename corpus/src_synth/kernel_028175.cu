// task: Apply Dolph-Chebyshev window to float audio frame
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data: input/output audio frame (float*), size: length of the frame (int)
// bounds: size > 0, data pointer is valid for at least 'size' elements
// launch: size divisible by block size

__device__ float dchebyshev(float x, int order) {
    if (order == 0) return 1.0f;
    if (order == 1) return cos(x);
    float p0 = 1.0f;
    float p1 = cos(x);
    for (int n = 2; n <= order; ++n) {
        float p = 2 * cos(x) * p1 - p0;
        p0 = p1;
        p1 = p;
    }
    return p1;
}

extern "C" __global__ void kernel_entry(float* data, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float t = 2.0f * idx / (size - 1) - 1.0f;
    float window = dchebyshev(t, 3);
    // Removed __syncthreads()
    data[idx] *= window; // Race condition here
}
