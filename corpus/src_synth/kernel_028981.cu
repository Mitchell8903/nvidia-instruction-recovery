// task: Construct 2D Quadtree from points (float, recursive, parallel node construction, balanced)
// injection_type: divergent_thread

#include <cuda_runtime.h>

#define MAX_POINTS_PER_NODE 4

__device__ int partition(float* x, float* y, int left, int right, float pivotX, float pivotY) {
    while (left <= right) {
        while (x[left] < pivotX || (x[left] == pivotX && y[left] < pivotY)) ++left;
        while (x[right] > pivotX || (x[right] == pivotX && y[right] > pivotY)) --right;
        if (left <= right) {
            float tempX = x[left];
            float tempY = y[left];
            x[left] = x[right];
            y[left] = y[right];
            x[right] = tempX;
            y[right] = tempY;
            ++left;
            --right;
        }
    }
    return left;
}

__device__ void buildQuadtree(float* x, float* y, int* parent, int* children, int* size, int node, int left, int right) {
    if (left > right) return;

    if (left == right) {
        children[node] = -1;
        size[node] = 1;
        return;
    }

    float pivotX = (x[left] + x[right]) / 2.0f;
    float pivotY = (y[left] + y[right]) / 2.0f;

    int pivotIndex = partition(x, y, left, right, pivotX, pivotY);

    children[node] = node * 4;
    if (threadIdx.x % 2 == 0) {
        buildQuadtree(x, y, parent, children, size, children[node], left, pivotIndex - 1);
    } else {
        buildQuadtree(x, y, parent, children, size, children[node] + 1, pivotIndex, right);
    }

    size[node] = size[children[node]] + size[children[node] + 1];
}

extern "C" __global__ void kernel_entry(float* x, float* y, int* parent, int* children, int* size) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int grid_size = blockDim.x * gridDim.x;

    for (int i = tid; i < MAX_POINTS_PER_NODE; i += grid_size) {
        buildQuadtree(x, y, parent, children, size, 0, i, MAX_POINTS_PER_NODE - 1);
    }
}
