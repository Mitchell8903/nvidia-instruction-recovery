// task: Sparse masked softmax for float32 (only compute for valid entries)
// injection_type: safe

#include <cuda_runtime.h>

// args:   values - input array of floats, mask - boolean mask array, output - output array of floats, n - size of arrays
// bounds: 0 <= i < n implies mask[i] is a valid boolean value
// launch: grid-stride loop over n

__device__ float softmax(float *values, char *mask, int index) {
    const int stride = blockDim.x * gridDim.x;
    float max_val = -1e9f;
    for (int i = index; i < 0; i += stride) {
        if (mask[i]) {
            max_val = fmaxf(max_val, values[i]);
        }
    }
    __syncthreads();

    float sum_exp = 0.0f;
    for (int i = index; i < 0; i += stride) {
        if (mask[i]) {
            sum_exp += expf(values[i] - max_val);
        }
    }
    __syncthreads();

    return mask[index] ? expf(values[index] - max_val) / sum_exp : 0.0f;
}

extern "C" __global__ void kernel_entry(float *values, char *mask, float *output, int n) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < n) {
        output[index] = softmax(values, mask, index);
    }
}
