// task: 3D inverse Db6 DWT X-slice processing (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: Input data slice as a 1D array, output: Output data slice as a 1D array, width: Width of the slice in pixels
// bounds: input and output must be at least 8 elements long
// launch: gridDim.x * blockDim.x must be equal to width

__device__ float inv_db6_filter[4] = {0.25f, -0.75f, 1.0f, -0.25f};

__device__ void apply_filter(float* data, int index) {
    float sum = 0.0f;
    for (int i = 0; i < 4; ++i) {
        int idx = index + i - 1;
        if (idx >= 0 && idx <= 8) { // Change the bound to detect an out-of-bounds read
            sum += inv_db6_filter[i] * data[idx];
        }
    }
    data[index] = sum;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index < width - 7) {
        apply_filter(output, index);
        __syncthreads();
        for (int i = 1; i < 4; ++i) {
            output[index] += inv_db6_filter[i] * output[index + i];
        }
    }
}
