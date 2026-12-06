// task: Generate normal variates using inverse transform sampling with a lookup table (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input:  pointer to input data (char)
// bounds: input size is multiples of sizeof(float)
// launch: grid-stride loop, block size 256
extern "C" __global__ void kernel_entry(char* input) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= *(const int*)input) return;

    float u = *(float*)(input + sizeof(int) + idx * sizeof(float));
    float normal_variate = -sqrt(-2.0f * log(1.0f - u)) * cos(2.0f * M_PI * u);

    // Output the result
    if (idx < *(const int*)input) {
        float* output = (float*)(input + sizeof(int) + idx * sizeof(float));
        *output = normal_variate;
    }
    __syncthreads();  // Missing synchronization barrier
}
