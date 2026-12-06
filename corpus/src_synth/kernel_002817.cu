// task: Sort primitives by Z-order curve for efficient BVH construction (float3 primitive_centroids, uint output_morton_code).
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float3* primitive_centroids, uint* output_morton_code, int num_primitives) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_primitives) return;

    float3 centroid = primitive_centroids[idx];
    long long morton_code = 0;

    // Extract coordinates
    float x = centroid.x;
    float y = centroid.y;
    float z = centroid.z;

    // Convert to integer values for Morton encoding
    int ix = __float2int_rn(x * 1024.0f);
    int iy = __float2int_rn(y * 1024.0f);
    int iz = __float2int_rn(z * 1024.0f);

    // Encode coordinates into Morton code
    for (int i = 0; i < 11; ++i) {
        morton_code |= ((ix & (1 << i)) ? (1ULL << (3 * i + 0)) : 0);
        morton_code |= ((iy & (1 << i)) ? (1ULL << (3 * i + 1)) : 0);
        morton_code |= ((iz & (1 << i)) ? (1ULL << (3 * i + 2)) : 0);
    }

    // Introduce RAW data race by removing __syncthreads()
    output_morton_code[idx] = morton_code;
}
