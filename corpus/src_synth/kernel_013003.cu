// task: Convert 3D tensor to 2D matrix (flatten) for float
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   output_matrix: [N, C, H, W] output tensor
// bounds: N >= 1, C >= 1, H >= 1, W >= 1
// launch: gridDim.x = ceil(N * C / blockDim.x), blockDim.x >= 1
extern "C" __global__ void kernel_entry(float* output_matrix, const float* input_tensor, int N, int C, int H, int W) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N * C) {
        int n = idx / C;
        int c = idx % C;
        // OOB READ: Shift read index by +1
        output_matrix[idx] = input_tensor[n * C * H * W + c * H * W + 1];
    }
}
