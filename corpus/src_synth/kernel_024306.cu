// task: Linear 1D interpolation of vector2f array
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float lerp(float a, float b, float t) {
    return a + (b - a) * t;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int size, float factor) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float t = static_cast<float>(idx) / (size - 1);
        int lower = static_cast<int>(t);
        if (lower >= size - 2) {
            output[idx] = input[size - 2];
        } else {
            int upper = lower + 1;
            output[idx] = lerp(input[lower], input[upper], t - lower); // OOB read here
        }
    }
}
