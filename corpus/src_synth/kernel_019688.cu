// task: Compute dot product of two 3D vectors (float3, warp reduction).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   vec1 - input vector 1 (float3), vec2 - input vector 2 (float3)
// bounds: none
// launch: grid size = block size = 1, threads per block = warp size

extern "C" __global__ void kernel_entry(float* result, const float3* vec1, const float3* vec2) {
    uint tid = threadIdx.x;
    float dotProduct = 0.0f;

    if (tid < 3) {
        dotProduct += vec1[0].x * vec2[0].x + vec1[0].y * vec2[0].y + vec1[0].z * vec2[0].z; // OOB read here
    }

    // Warp reduction
    __shared__ float s_dotProduct[32];
    s_dotProduct[tid] = dotProduct;
    __syncthreads();

    for (int s = 16; s > 0; s >>= 1) {
        if (tid < s) {
            s_dotProduct[tid] += s_dotProduct[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        result[0] = s_dotProduct[0];
    }
}
