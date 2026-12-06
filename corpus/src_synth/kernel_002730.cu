// task: Generate cosine-weighted hemisphere samples (float2 uniform_samples, float3 normal, float3 output_direction).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   uniform_samples: Input float2 array of uniform samples in [0,1).
// bounds: None.
// launch: Grid-stride loop over unique (x,y) pairs.

__device__ float3 sample_cosine_hemisphere(float u, float v, const float3& normal) {
    float r = sqrtf(u);
    float theta = 2.0f * M_PI * v;
    float x = r * cosf(theta);
    float y = r * sinf(theta);

    float3 sample;
    if (normal.z >= 0.0f) {
        sample.x = normal.x * x - normal.y * y;
        sample.y = normal.x * y + normal.y * x;
        sample.z = sqrtf(1.0f - sample.x * sample.x - sample.y * sample.y);
    } else {
        sample.x = normal.x * x - normal.y * y;
        sample.y = normal.x * y + normal.y * x;
        sample.z = -sqrtf(1.0f - sample.x * sample.x - sample.y * sample.y);
    }

    return sample;
}

extern "C" __global__ void kernel_entry(float2* uniform_samples, float3* normal, float3* output_direction) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 0 && idx < gridDim.x * blockDim.x) {
        int x = idx % gridDim.x;
        int y = idx / gridDim.x;

        float2 sample = uniform_samples[idx];
        float3 dir = sample_cosine_hemisphere(sample.x, sample.y, normal[y]);
        output_direction[idx] = dir; // Remove __syncthreads() here to introduce WAR race
    }
}
