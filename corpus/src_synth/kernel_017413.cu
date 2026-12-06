// task: Compute cross product for N vector pairs (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float3 crossProduct(float3 a, float3 b) {
    return make_float3(a.y * b.z - a.z * b.y,
                       a.z * b.x - a.x * b.z,
                       a.x * b.y - a.y * b.x);
}

extern "C" __global__ void kernel_entry(float* out, const float3* in, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        float3 vecA = in[idx];
        float3 vecB = in[N + idx];
        float3 result = crossProduct(vecA, vecB);
        out[2 * idx] = result.x;  // Write to the same address without coordination
        out[N + 2 * idx] = result.y;
        out[3 * N + 2 * idx] = result.z;
    }
}
