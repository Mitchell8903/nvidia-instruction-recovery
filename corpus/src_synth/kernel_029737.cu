// task: JFA finalization: calculate float squared Euclidean distance from JFA output.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   jfa_output: pointer to float array containing JFA output
// bounds: gridDim.x * blockDim.x threads, each thread processes one element
// launch: 1D launch with gridDim.x = N (number of elements), blockDim.x = 256
extern "C" __global__ void kernel_entry(float* jfa_output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    float distance = 0.0f;

    if (idx < gridDim.x * blockDim.x) {
        float val = jfa_output[idx]; // out-of-bounds read here
        distance += val * val; // squared Euclidean distance
    }

    __syncthreads();

    float sum = 0.0f;
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sum += jfa_output[idx + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        jfa_output[blockIdx.x] = distance + sum;
    }
}
