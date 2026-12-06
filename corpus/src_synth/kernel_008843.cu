// task: Connected Components Labeling (2-pass, second pass label propagation, single kernel)
// injection_type: safe

#include <cuda_runtime.h>

// args:   src_ptr [input array of pixel labels], dst_ptr [output array for updated labels], width [width of image], height [height of image]
// bounds: 0 <= x < width, 0 <= y < height, src_ptr[i] is a valid label (non-negative integer)
// launch: gridDim.x = (width + blockDim.x - 1) / blockDim.x, gridDim.y = (height + blockDim.y - 1) / blockDim.y

__device__ int find_root(int* labels, int idx) {
    while (labels[idx] != idx) {
        idx = labels[idx];
    }
    return idx;
}

extern "C" __global__ void kernel_entry(char* src_ptr, char* dst_ptr, short width, short height, int* labels) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    long long idx = static_cast<long long>(y) * width + x;
    dst_ptr[idx] = find_root(labels, src_ptr[idx]);
}
