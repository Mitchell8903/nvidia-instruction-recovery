// task: Compute the Euclidean distance to a target in 3D (float3)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: float3 array, n: int, target: float3, output: float*
// bounds: 0 <= i < n
// launch: grid stride loop over i

__device__ float euclidean_distance(float x1, float y1, float z1, float x2, float y2, float z2) {
    return sqrtf((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1) + (z2 - z1) * (z2 - z1));
}

extern "C" __global__ void kernel_entry(float3* input, int n, float3 target, float* output) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    // Removed __syncthreads() here
    output[i] = euclidean_distance(input[i].x, input[i].y, input[i].z, target.x, target.y, target.z);
}
