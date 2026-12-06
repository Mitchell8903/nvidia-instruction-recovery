// task: Compute a hash for grid cell properties (int, FNV-1a per cell)
// injection_type: safe

#include <cuda_runtime.h>

#define FNV_OFFSET 14695981039346656037ULL

__device__ unsigned long long fnv1a(unsigned long long hash, int value) {
    hash ^= static_cast<unsigned long long>(value);
    hash *= FNV_OFFSET;
    return hash;
}

extern "C" __global__ void kernel_entry(int* properties, unsigned long long* hashes, int width, int height, int depth) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || z >= depth) return;

    unsigned long long hash = FNV_OFFSET;
    for (int i = 0; i < 3; ++i) {
        hash = fnv1a(hash, properties[(z * height + y) * width + x]);
    }

    hashes[(z * height + y) * width + x] = hash;
}
