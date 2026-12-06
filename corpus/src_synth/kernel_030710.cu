// task: Ray Tracing 3D sound attenuation calculation per path segment (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   pos - ray origin [3 floats], dir - ray direction [3 floats], dist - distance to hit [float], attenuation - output attenuation factor [float*]
// bounds: pos, dir non-zero, valid distances and attenuation pointer
// launch: 1 block per segment with size equal to number of segments

__device__ float attenuate(float distance) {
    const float absorption = 0.05f; // Example absorption coefficient
    return exp(-absorption * distance);
}

extern "C" __global__ void kernel_entry(const float3* pos, const float3* dir, const float* dist, float* attenuation, int num_segments) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < num_segments) {
        float segment_dist = dist[idx];
        float segment_attenuation = attenuate(segment_dist);
        
        __syncthreads(); // Introduce barrier divergence
        atomicAdd(&attenuation[idx], segment_attenuation);
    }
}
