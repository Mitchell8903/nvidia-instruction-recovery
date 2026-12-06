// task: Compute 1D IFFT for `float` audio segments and extract watermark additively.
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, float* watermark, int segment_size) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= segment_size) return;

    // Compute IFFT of the segment
    float re = 0.0f, im = 0.0f;
    for (int k = 0; k < segment_size; ++k) {
        long long idx = static_cast<long long>(k) * index % segment_size;
        if (idx >= segment_size) continue;
        float angle = -2.0f * M_PI * k / segment_size;
        re += input[idx] * cos(angle);
        im -= input[idx] * sin(angle);
    }

    // Add watermark
    output[index + 1] = re + watermark[index]; // Out-of-bounds write here
}
