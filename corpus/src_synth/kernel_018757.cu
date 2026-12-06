// task: Refine SLIC boundaries using `int` labels and `atomicCAS` for label conflicts
// injection_type: safe

#include <cuda_runtime.h>

// args:   in_labels: input image labels, out_labels: output boundary refined labels, width: image width, height: image height
// bounds: in_labels and out_labels are valid for the entire grid extent
// launch: 1D grid of (width * height) threads

__device__ int refineBoundary(int x, int y, int* in_labels, int* out_labels, int width, int height) {
    const int idx = y * width + x;
    const int label = in_labels[idx];
    
    if (x > 0 && x < width - 1 && y > 0 && y < height - 1) {
        const int left = in_labels[(y * width) + (x - 1)];
        const int right = in_labels[(y * width) + (x + 1)];
        const int up = in_labels[((y - 1) * width) + x];
        const int down = in_labels[((y + 1) * width) + x];
        
        if ((left != label && left == right) || 
            (right != label && right == up) || 
            (up != label && up == left) || 
            (down != label && down == left)) {
            atomicCAS(&out_labels[idx], label, min(left, right));
        }
    }
    
    return 0;
}

extern "C" __global__ void kernel_entry(int* in_labels, int* out_labels, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (x < width && y < height) {
        refineBoundary(x, y, in_labels, out_labels, width, height);
    }
}
