// task: Calculate maximum absolute difference between two state vectors (float, L_inf norm, complex<float>)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float abs_complex(float x, float y) {
    return sqrt(x * x + y * y);
}

extern "C" __global__ void kernel_entry(const float* state1, const float* state2, float* max_diff, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float diff = fabsf(state1[idx] - state2[idx]);
        if (diff > *max_diff) {
            *max_diff = diff; // WAW race: multiple threads can write to *max_diff
        }
    }
}
