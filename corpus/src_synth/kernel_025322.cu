// task: General: Calculate pairwise Cosine similarity for `float4` vectors
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   v1 (pointer to first vector), v2 (pointer to second vector), n (number of vectors)
// bounds: n > 0, v1 and v2 are aligned and accessible
// launch: grid stride loop, each thread computes one cosine similarity

__device__ float dotProduct(const float4& a, const float4& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

__device__ float magnitude(const float4& v) {
    return sqrtf(dotProduct(v, v));
}

extern "C" __global__ void kernel_entry(float* output, const float4* v1, const float4* v2, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        const float4& a = v1[idx];
        const float4& b = v2[idx];
        float magA = magnitude(a);
        float magB = magnitude(b);
        // Removed the check for zero magnitudes
        output[idx] = dotProduct(a, b) / (magA * magB); // WAW race here
    }
}
