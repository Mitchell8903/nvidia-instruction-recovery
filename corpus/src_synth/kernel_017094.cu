// task: Build AABB tree (top-down, Morton codes, float3)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data: pointer to array of points, n: number of points, out: output AABB nodes
// bounds: none
// launch: grid-stride loop over all points, shared memory for point storage and Morton codes

__device__ void morton_encode(float3 p, int* code) {
    unsigned int x = __float_as_uint(p.x);
    unsigned int y = __float_as_uint(p.y);
    unsigned int z = __float_as_uint(p.z);
    code[0] = (x | (y << 1)) ^ (z << 2);
}

__device__ bool compare_morton(int a, int b) {
    return a < b;
}

extern "C" __global__ void kernel_entry(float3* data, int n, float3* out) {
    extern __shared__ float3 shared_data[];
    extern __shared__ int shared_codes[];

    const int tid = threadIdx.x;
    const int bid = blockIdx.x * blockDim.x;
    const long long idx = (long long)bid + tid;

    if (idx < n) {
        shared_data[tid] = data[idx];
        morton_encode(data[idx], &shared_codes[tid]);
    }

    // Remove this syncthreads to introduce the race
    // __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && idx + s < n) {
            shared_data[tid] = compare_morton(shared_codes[tid], shared_codes[tid + s]) ? shared_data[tid] : shared_data[tid + s];
            shared_codes[tid] = shared_codes[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0 && idx < n) {
        out[idx] = shared_data[0];
    }
}
