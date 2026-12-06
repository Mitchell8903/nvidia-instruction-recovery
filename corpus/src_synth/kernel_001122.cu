// task: Gather elements from tensor using a 2D index array, float32.
// injection_type: safe

#include <cuda_runtime.h>

// args:   in_tensor[width*height], index_array[width*height], out_tensor[width]
// bounds: width, height > 0; index_array values are within [0, width-1]
// launch: gridDim.x = 1, blockDim.x = width

extern "C" __global__ void kernel_entry(float* in_tensor, int* index_array, float* out_tensor, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < width * height) {
        int row = idx / width;
        int col = idx % width;
        int gather_idx = index_array[idx];
        
        if (gather_idx >= 0 && gather_idx < width) {
            out_tensor[row] += in_tensor[row * width + gather_idx];
        }
    }
}
