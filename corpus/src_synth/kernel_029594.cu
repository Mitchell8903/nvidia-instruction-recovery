// task: Aggregate per-component vertex positions for center of mass calculation (float3, cooperative groups)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   pos: input vertex positions as float3 array, n: number of vertices
// bounds: pos is at least n*3 floats long, 0 <= n <= INT_MAX/3
// launch: 1 block per thread, 256 threads per block

__device__ float3 addFloat3(float3 a, float3 b) {
    return make_float3(a.x + b.x, a.y + b.y, a.z + b.z);
}

extern "C" __global__ void kernel_entry(const float* pos, int n, float3* out) {
    if (n == 0) return;

    // Initialize sum to zero
    float3 sum = make_float3(0.0f, 0.0f, 0.0f);

    // Grid-stride loop for aggregation
    for (long long i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        // Bounds check
        if (i < n) {
            sum = addFloat3(sum, make_float3(pos[i*3], pos[i*3+1], pos[i*3+2]));
        }
    }

    // Write the result to global memory without atomicity
    out[0] = sum;
}
