// task: Compute Gaussian blur 1D vertical (half, shared memory)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: input data, output: output data, width: width of the input array
// bounds: input size is at least 1, width is at least 3 and odd
// launch: gridDim.x * blockDim.x = width

__device__ float gaussian(float x) {
    return (1.0f / (sqrt(2.0f * M_PI))) * exp(-0.5f * x * x);
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width) {
    extern __shared__ float sdata[];

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int half_width = (width - 1) / 2;

    if (idx < width) {
        sdata[threadIdx.x] = input[idx];
        __syncthreads();

        float sum = 0.0f;
        for (int j = -half_width; j <= half_width; ++j) {
            int neighbor_idx = idx + j;
            // Out-of-bounds write: removed the bounds check
            sum += sdata[j + half_width] * gaussian(j);
        }

        output[idx] = sum / gaussian(0.0f);
    }
}
