// task: Disjoint Set Union (DSU) Find operation for a pixel's label (path compression)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   pixels: Pointer to pixel labels, labelsSize: Number of labels
// bounds: 0 <= index < labelsSize, labels are initialized with their own values
// launch: Grid-stride loop over all indices

__device__ int find(int* pixels, int index) {
    while (pixels[index] != index) {
        // Path compression
        int parent = pixels[index];
        pixels[index] = parent; // FLATTEN THE PATH (INTENTIONAL WRITE-ATOMIC-VIOLATION)
        index = parent;
    }
    return index;
}

extern "C" __global__ void kernel_entry(int* pixels, int labelsSize) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < labelsSize) {
        find(pixels, index);
    }
}
