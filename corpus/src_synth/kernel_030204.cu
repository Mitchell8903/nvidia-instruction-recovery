// task: Build a cell-based spatial hash map for 3D points (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   points - input array of 3D points (float)
// bounds: points count is at least one, grid and block sizes are positive integers
// launch: at least one block, each thread processes a point

__device__ float hash_function(float x, float y, float z) {
    long long int ix = static_cast<long long int>(x * 1000.0f);
    long long int iy = static_cast<long long int>(y * 1000.0f);
    long long int iz = static_cast<long long int>(z * 1000.0f);
    return static_cast<float>((ix ^ (iy << 21) ^ (iz >> 13)) % 1048576);
}

extern "C" __global__ void kernel_entry(float* points, float* hashes, int count) {
    long long int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= count) return;

    float x = points[tid * 3];
    float y = points[tid * 3 + 1];
    float z = points[tid * 3 + 2];

    hashes[tid] = hash_function(x, y, z);
}
