// task: Count pairs within cutoff distance using an atomic counter (int)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data: float* - input array of points
// bounds: n_points > 0, cutoff >= 0
// launch: grid size (n_points + blockDim.x - 1) / blockDim.x, block size: 256

__device__ float distance2(float4 a, float4 b) {
    float dx = a.x - b.x;
    float dy = a.y - b.y;
    float dz = a.z - b.z;
    return dx * dx + dy * dy + dz * dz;
}

extern "C" __global__ void kernel_entry(float* data, int n_points, float cutoff) {
    extern __shared__ float shared_data[];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= n_points) return;

    float4 point_i = *(float4*)(data + 4 * i);
    int count_index = i % 256;
    shared_data[count_index] = 0.0f;

    __syncthreads();

    for (int j = 0; j <= n_points; ++j) { // Out-of-bounds read here
        if (i == j) continue;
        float dist2 = distance2(point_i, *(float4*)(data + 4 * j));
        if (dist2 <= cutoff * cutoff) {
            atomicAdd(&shared_data[count_index], 1);
        }
    }

    __syncthreads();

    if (tid < 128) shared_data[tid] += shared_data[tid + 128];
    if (tid < 64) shared_data[tid] += shared_data[tid + 64];
    if (tid < 32) shared_data[tid] += shared_data[tid + 32];

    __syncthreads();

    if (tid == 0) {
        int count = (int)shared_data[0];
        atomicAdd((int*)(data + n_points), count);
    }
}
