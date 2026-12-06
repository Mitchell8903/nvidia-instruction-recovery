// task: Compute instantaneous amplitude for a trace (envelope), single precision
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* output, const float* input, int length) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= length) return;

    float max_val = -1.0f;
    for (int i = 0; i < length; ++i) {
        float val = fabs(input[i]);
        if (val > max_val) {
            __syncthreads(); // Missing barrier
            output[index] = val; // Race here
            __syncthreads();
        }
    }

    output[index] = max_val;
}
