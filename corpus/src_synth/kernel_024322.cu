// task: Catmull-Rom 3D interpolation (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float4 *input - input points array, float4 *output - output points array, int numPoints - number of points in the array, float t - interpolation parameter
// bounds: numPoints > 0, 0 <= t <= 1
// launch: grid-stride loop, linear memory access

__device__ float4 interpolateCatmullRom(float4 p0, float4 p1, float4 p2, float4 p3, float t) {
    float s = (t * t * t - 3 * t * t + 3 * t - 1) / 6.0f;
    float f = (-t * t * t + 3 * t * t - 3 * t + 1) / 6.0f;
    float a = (t * t * t - 2 * t * t + t) / 2.0f;
    float g = (-t * t * t + t * t) / 2.0f;

    return make_float4(s * p0.x + f * p1.x + a * p2.x + g * p3.x,
                       s * p0.y + f * p1.y + a * p2.y + g * p3.y,
                       s * p0.z + f * p1.z + a * p2.z + g * p3.z,
                       s * p0.w + f * p1.w + a * p2.w + g * p3.w);
}

extern "C" __global__ void kernel_entry(float4 *input, float4 *output, int numPoints, float t) {
    if (blockIdx.x * blockDim.x + threadIdx.x < numPoints) {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        float4 p0 = input[(idx - 1 + numPoints) % numPoints];
        float4 p1 = input[idx];
        float4 p2 = input[(idx + 1) % numPoints];
        float4 p3 = input[(idx + 3) % numPoints]; // OOB read here

        output[idx] = interpolateCatmullRom(p0, p1, p2, p3, t);
    }
}
