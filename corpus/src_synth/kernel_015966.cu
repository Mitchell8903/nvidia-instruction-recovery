// task: Pad 2D input array with zeros for stencil computations (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: pointer to input data, output: pointer to output data, width: width of the input/output arrays, height: height of the input/output arrays
// bounds: width and height are positive integers
// launch: grid stride loop over output array elements

__device__ float getSafeValue(float* arr, int width, int x, int y) {
    if (x >= 0 && x < width && y >= 0 && y < width) {
        return arr[y * width + x];
    } else {
        return 0.0f;
    }
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < width && idy < height) {
        output[idy * width + idx] = getSafeValue(input, width, idx - 1, idy); // Remove __syncthreads()
        float val2 = getSafeValue(input, width, idx + 1, idy);
        float val3 = getSafeValue(input, width, idx, idy - 1);
        float val4 = getSafeValue(input, width, idx, idy + 1);
        output[idy * width + idx] += val2 + val3 + val4; // Write after read
    }
}
