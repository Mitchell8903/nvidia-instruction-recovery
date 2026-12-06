// task: Catmull-Rom 1D interpolation using varying tension parameter (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int size, float tension) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= size || idx <= 0 || idx >= size - 1) {
        output[idx] = input[idx];
        return;
    }
    
    float h = 1.0f;
    float v0 = input[idx - 1];
    float v1 = input[idx];
    float v2 = input[idx + 1];
    float v3 = input[idx + 2];
    
    float t0 = (v2 - v0) * tension / h;
    float t1 = (v3 - v1) * tension / h;
    float s0 = v1 + t0;
    float s1 = v2 - t1;
    
    if (idx == 1 || idx == size - 2) {
        output[idx] = input[idx];
        return;
    }
    
    float t = idx - float(idx);
    float a0 = 2.0f * s0 - 3.0f * v1 + s1;
    float a1 = -a0 + 3.0f * v1 - 2.0f * s0 - s1;
    float a2 = 3.0f * v1 - 2.0f * s1 - s0;
    float a3 = -a0 + s0;
    
    output[idx] = a0 + a1 * t + a2 * t * t + a3 * t * t * t;
}
