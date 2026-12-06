// task: Multi-energy CT material decomposition, float, forward projection of basis materials
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: [in] input image data (float)
//        weights: [in] material weights for each energy bin (float)
//        projections: [out] forward projected data (float)
// bounds: input, weights are 2D arrays with dimensions [height][width]
// launch: gridDim.x = width, blockDim.x = block size
extern "C" __global__ void kernel_entry(float* __restrict__ input,
                                         float* __restrict__ weights,
                                         float* __restrict__ projections,
                                         int height,
                                         int width) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= width) return;

    float sum = 0.0f;
    for (int y = 0; y < height; ++y) {
        sum += input[y * width + x] * weights[y]; // Out-of-bounds read here
    }
    projections[x] = sum;
}
