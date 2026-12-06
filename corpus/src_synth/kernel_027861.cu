// task: Recursive 1st order IIR low-pass filter (float, in-place)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data - input/output array of floats
// bounds: data is at least size blocks.x * threads.x
// launch: grid-stride loop with block size equal to or greater than 1

__device__ float iir_filter(float in, float prev_out, float alpha) {
    return alpha * prev_out + (1.0f - alpha) * in;
}

extern "C" __global__ void kernel_entry(float* data, float alpha) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = gridDim.x * blockDim.x;

    float prev_out = 0.0f;
    if (idx > 0) {
        prev_out = data[idx - 1];
    }

    for (; idx < blockDim.x * gridDim.x; idx += stride) {
        float in = data[idx];
        __syncthreads(); // Remove this barrier
        float out = iir_filter(in, prev_out, alpha);
        data[idx] = out;
        prev_out = out;
    }
}
