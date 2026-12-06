// task: Map 3D texture coordinates to 2D screen coordinates (float3 to float2)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float2 mapToScreen(float3 pos) {
    // Simple projection for demonstration purposes
    float x = pos.x / pos.z;
    float y = pos.y / pos.z;
    return make_float2(x, y);
}

extern "C" __global__ void kernel_entry(float *out, const float3 *in, int N) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i <= N) {  // Out-of-bounds read introduced here
        out[i*2] = mapToScreen(in[i]).x;
        out[i*2+1] = mapToScreen(in[i]).y;
    }
}
