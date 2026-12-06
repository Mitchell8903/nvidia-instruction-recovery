// task: Compute local pixel similarity for graph-cut edge weights (e.g., using `exp(-diff^2)`)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in1: input image 1, in2: input image 2, out: output weights, width: image width, height: image height
// bounds: width and height are positive integers
// launch: grid-stride loop over the entire image
extern "C" __global__ void kernel_entry(const float* in1, const float* in2, float* out, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return; // Bounds check

    long long idx = y * width + x;
    float diff1 = in1[idx] - in2[idx];
    float diff2 = in2[idx] - in1[idx];
    out[idx] = exp(-diff1 * diff1);
    out[idx] = exp(-diff2 * diff2); // WAW data race here
}
