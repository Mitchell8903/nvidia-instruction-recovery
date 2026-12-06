// task: Convert NCHW to NHWC format for 4D float tensor
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input - Input tensor in NCHW format, output - Output tensor in NHWC format, channels - Number of channels, height - Height of the tensor, width - Width of the tensor
// bounds: input and output tensors must be properly allocated with enough space to hold the data. channels, height, and width must be non-negative.
// launch: Launch with a grid size that covers all elements in the NCHW format and a block size of at least one thread per element.
extern "C" __global__ void kernel_entry(float* input, float* output, int channels, int height, int width) {
    long long linearIndex = blockIdx.x * blockDim.x + threadIdx.x;
    if (linearIndex < static_cast<long long>(channels * height * width)) {
        int n = linearIndex / (height * width);
        int c = (linearIndex % (height * width)) / width;
        int h = (linearIndex % (height * width)) % width;
        int w = 0; // Not used, just to match the NCHW index calculation

        output[(n * height + h) * channels + c] = input[linearIndex]; // OOB read: access a[tid + offset + 1]
    }
}
