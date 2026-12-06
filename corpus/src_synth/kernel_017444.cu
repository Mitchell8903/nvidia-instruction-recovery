// task: Compute relative transformation between N pairs of HTMs (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float3 calculate_relative_transform(float4 htm1, float4 htm2) {
    // Extract individual components from quaternions
    float x1 = htm1.x, y1 = htm1.y, z1 = htm1.z, w1 = htm1.w;
    float x2 = htm2.x, y2 = htm2.y, z2 = htm2.z, w2 = htm2.w;

    // Compute the relative quaternion
    float rx = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2;
    float ry = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2;
    float rz = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2;
    float rw = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2;

    // Normalize the relative quaternion
    float norm = sqrtf(rx * rx + ry * ry + rz * rz + rw * rw);
    return make_float3(rx / norm, ry / norm, rz / norm);
}

extern "C" __global__ void kernel_entry(float4* htm_pairs, float3* results, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Load HTM pairs
    float4 htm1 = htm_pairs[idx];
    float4 htm2 = htm_pairs[idx + N];

    // Calculate relative transformation
    results[idx] = calculate_relative_transform(htm1, htm2);

    __syncthreads();
}
