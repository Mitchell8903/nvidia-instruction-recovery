// task: Transpose 3D tensor (e.g., DHW to HWD) for float
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   src_data - input 3D tensor data, dst_data - output 3D tensor data
// bounds: src_data is of size D x H x W, dst_data is of size H x W x D
// launch: (H * W) x (D / blockDim.x) with D being a multiple of blockDim.x

extern "C" __global__ void kernel_entry(float* src_data, float* dst_data, int D, int H, int W) {
    int h = blockIdx.y * blockDim.y + threadIdx.y;
    int w = blockIdx.x * blockDim.x + threadIdx.x;

    if (h < H && w < W) {
        for (int d = 0; d <= D; d += blockDim.x) { // Change '<' to '<='
            int src_idx = d * H * W + h * W + w;
            int dst_idx = h * W * D + w * D + d;

            if (d + threadIdx.x < D) {
                dst_data[dst_idx] = src_data[src_idx];
            }
        }
    }
}
