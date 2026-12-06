// task: Collect path contributions from a specific light type only (float3, light type check)
// injection_type: divergent_thread

#include <cuda_runtime.h>
#define FLOAT3_SIZE 12

__device__ float3 read_float3(const char* data, int index) {
    return {data[index * FLOAT3_SIZE + 0], data[index * FLOAT3_SIZE + 4], data[index * FLOAT3_SIZE + 8]};
}

__device__ void write_float3(char* data, int index, const float3& value) {
    data[index * FLOAT3_SIZE + 0] = value.x;
    data[index * FLOAT3_SIZE + 4] = value.y;
    data[index * FLOAT3_SIZE + 8] = value.z;
}

__device__ void add_float3(float3* a, const float3& b) {
    a->x += b.x;
    a->y += b.y;
    a->z += b.z;
}

extern "C" __global__ void kernel_entry(
    char* path_contribs, int num_paths,
    float light_type_to_collect, float light_type_mask
) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index >= num_paths) {
        return;
    }

    float3 contrib = read_float3(path_contribs, index);
    float light_type = path_contribs[index * FLOAT3_SIZE + 12]; // Assuming light type is stored at the end of the float3

    if ((light_type == light_type_to_collect) && (light_type_mask == light_type)) {
        add_float3(&contrib, {0.0f, 1.0f, 0.0f}); // Example modification
    }

    if (threadIdx.x < 128) { __syncthreads(); } // Injected barrier divergence

    write_float3(path_contribs, index, contrib);
}
