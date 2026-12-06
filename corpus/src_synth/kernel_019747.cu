// task: Filter 3D points by color threshold (float3, RGB).
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float4* in_points, float4* out_points, int width, int height, int depth, float r_threshold, float g_threshold, float b_threshold) {
    const long long idx = (blockIdx.z * gridDim.y + blockIdx.y) * blockDim.y * blockDim.x + 
                          (blockIdx.x * blockDim.x + threadIdx.x);
    
    if (idx < width * height * depth) {
        float3 point_color = make_float3(in_points[idx].x, in_points[idx].y, in_points[idx].z);
        if (point_color.x >= r_threshold && point_color.y >= g_threshold && point_color.z >= b_threshold) {
            out_points[idx] = in_points[idx];
        } else {
            out_points[idx] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        
        if (threadIdx.x < blockDim.x / 2) {  // Introduce barrier divergence
            __syncthreads();
        }
    }
}
