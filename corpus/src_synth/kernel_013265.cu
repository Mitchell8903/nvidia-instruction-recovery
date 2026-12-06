// task: Calculate magnitude of a 3D vector field (float3 to float)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int n) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (index >= static_cast<long long>(n)) {
        return;
    }
    
    const float3 vec = *(float3*)&input[index];
    float magnitude = sqrtf(vec.x * vec.x + vec.y * vec.y + vec.z * vec.z);
    
    output[index] = magnitude;
}
