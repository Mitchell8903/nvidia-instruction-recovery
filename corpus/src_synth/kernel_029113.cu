// task: Colorize points based on their classification label (int label to uchar3 color)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float x - point position in 2D space
//         int label - point classification label [0, num_labels)
// bounds: grid.x is the number of points to process
// launch: each thread processes one point (1D grid)

__device__ uchar3 get_color(int label) {
    switch (label % 7) { // Example color scheme with 7 colors
        case 0: return make_uchar3(255, 0, 0);
        case 1: return make_uchar3(0, 255, 0);
        case 2: return make_uchar3(0, 0, 255);
        case 3: return make_uchar3(255, 255, 0);
        case 4: return make_uchar3(255, 0, 255);
        case 5: return make_uchar3(0, 255, 255);
        case 6: return make_uchar3(128, 128, 128);
    }
    return make_uchar3(0, 0, 0); // Default color if label out of range
}

extern "C" __global__ void kernel_entry(float* x, int* labels, uchar3* colors) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= gridDim.x * blockDim.x) { // Bounds check removed
        colors[idx] = get_color(labels[idx]);
    }
}
