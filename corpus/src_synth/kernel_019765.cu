// task: Normalize a 4D vector (float4, fused with reciprocal sqrt).
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float4* input, float4* output, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float4 vec = input[idx];
    float len2 = vec.x * vec.x + vec.y * vec.y + vec.z * vec.z + vec.w * vec.w;
    output[idx] = make_float4(vec.x / len2, vec.y / len2, vec.z / len2, vec.w / len2); // WAW race here
}
