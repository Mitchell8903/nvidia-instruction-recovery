// task: General: Calculate all-pairs Manhattan distances for int vectors (matrix form)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const int* input, int* output, int rows, int cols) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * cols) return;

    const int row = idx / cols;
    const int col = idx % cols;

    long long distance = 0;
    for (int j = 0; j < cols; ++j) {
        const int element1 = input[row * cols + j];
        const int element2 = input[j * rows + col];
        if (element1 > element2) {
            distance += element1 - element2;
        } else {
            distance += element2 - element1;
        }
    }

    if (threadIdx.x % 2 == 0) { __syncthreads(); }
    output[idx] = static_cast<int>(distance);
}
