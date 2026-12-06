// task: Reshape 2D tensor to 3D tensor, float32.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: Input 2D tensor of shape (rows * cols), output: Output 3D tensor of shape (depth, rows, cols)
// bounds: rows, cols, depth must be non-negative and the total number of elements match between input and output
// launch: gridDim.x = ceil(depth / blockDim.z), gridDim.y = ceil(rows / blockDim.y), block.x = cols

__device__ void reshape_2d_to_3d(const float* input, float* output, int rows, int cols, int depth) {
    const long long linearIdx = blockIdx.x * blockDim.z + threadIdx.z;
    if (linearIdx < depth) {
        for (long long row = blockIdx.y * blockDim.y; row <= rows; row += blockDim.y) { // Shifted read index by +1
            if (row >= rows) break;

            for (long long col = 0; col < cols; ++col) {
                const int inputIdx = (row * cols + col);
                const int outputIdx = ((linearIdx * rows + row) * cols + col);
                output[outputIdx] = input[inputIdx];
            }
        }
    }
}

extern "C" __global__ void kernel_entry(const float* input, float* output, int rows, int cols, int depth) {
    reshape_2d_to_3d(input, output, rows, cols, depth);
}
