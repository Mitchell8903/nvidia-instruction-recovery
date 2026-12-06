// task: Calculate barycentric interpolation for a 2D point within a triangle (float3)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   p - point to interpolate, v0, v1, v2 - vertices of the triangle, w0, w1, w2 - weights at vertices
// bounds: p.x, p.y within [v0.x, v2.x], p.y within [v0.y, v2.y]
// launch: 1 thread per point

__device__ float interpolate(float x, float y, float a, float b, float c) {
    return (x * a + y * b + (1.0f - x - y) * c);
}

extern "C" __global__ void kernel_entry(const float3* p, const float2* v0, const float2* v1, const float2* v2, const float* w0, const float* w1, const float* w2, float* result) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < gridDim.x * blockDim.x) {
        float px = p[idx].x;
        float py = p[idx].y;
        
        // Barycentric coordinates
        float alpha = interpolate(px, py, v0[0].x, v1[0].x, v2[0].x);
        float beta = interpolate(px, py, v0[0].y, v1[0].y, v2[0].y);
        
        // Interpolate weights
        float interpolated_weight = interpolate(alpha, beta, w0[idx], w1[idx], w2[idx]);
        
        result[idx] = interpolated_weight;  // Out-of-bounds read here: w2[idx + 1]
    }
}
