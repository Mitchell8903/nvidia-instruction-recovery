// task: Calculate size and depth of a GP tree.
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* treeData, int* sizes, int* depths) {
    const long long nodeIndex = blockIdx.x * blockDim.x + threadIdx.x;
    if (nodeIndex >= gridDim.x * blockDim.x) return;

    const char* node = treeData + 4 * nodeIndex; // Each node is 4 bytes: size, depth, left child index, right child index
    const int size = *reinterpret_cast<const int*>(node);
    const int depth = *reinterpret_cast<const int*>(node + sizeof(int));

    sizes[nodeIndex] = size;
    depths[nodeIndex] = depth; // Out-of-bounds write here
}
