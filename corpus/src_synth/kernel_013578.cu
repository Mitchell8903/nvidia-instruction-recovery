// task: SIRT image update, float, (I = I + lambda * error), in-place
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   I - input/output image (float*), error - computed error (float*), lambda - step size (float)
// bounds: width and height are positive integers, within grid-stride loop
// launch: (width * height) threads per block

extern "C" __global__ void kernel_entry(float* I, float* error, float lambda) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    int width = blockDim.x * gridDim.x;

    if (idx < width * width) {
        I[idx] += lambda * error[idx];
        __syncthreads();
    }
}
