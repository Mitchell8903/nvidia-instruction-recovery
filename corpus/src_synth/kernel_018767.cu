// task: Connected components label resolution with `__ldg` for equivalence table and `__stwb` for write-back
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   img: input image data, rows: number of rows, cols: number of columns, eq_table: equivalence table, label_map: output label map
// bounds: img is a 2D array with dimensions [rows][cols], eq_table and label_map are 1D arrays with size max_label
// launch: grid-stride loop over rows, blocks per row

__device__ __forceinline__ int find_root(int idx, const int* eq_table) {
    while (idx != eq_table[idx]) {
        idx = eq_table[idx];
    }
    return idx;
}

extern "C" __global__ void kernel_entry(char* img, long long rows, long long cols, const int* eq_table, int* label_map, long long max_label) {
    long long row = blockIdx.y * blockDim.y + threadIdx.y;
    long long col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < rows && col < cols) {
        long long idx = row * cols + col;
        char pixel = img[idx];
        int label = find_root(pixel, eq_table);

        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        __stwb(label_map + idx, label);
    }
}
