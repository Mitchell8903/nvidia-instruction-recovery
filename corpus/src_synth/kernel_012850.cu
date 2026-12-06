// task: 3D Tensor element-wise add (C[d,h,w]=A[d,h,w]+B[d,h,w])
// injection_type: war_data_race

#include <cuda_runtime.h>

// args: A[input tensor], B[input tensor], C[output tensor], d[depth], h[height], w[width]
// bounds: 0 <= d < D, 0 <= h < H, 0 <= w < W
// launch: (D+255)/256, (H+31)/32, (W+31)/32

__device__ void add(float a, float b, float &c) {
    c = a + b;
}

extern "C" __global__ void kernel_entry(const float *A, const float *B, float *C, int D, int H, int W) {
    long long idx = (blockIdx.z * gridDim.y + blockIdx.y) * blockDim.z * blockDim.y * blockDim.x +
                   (blockIdx.x * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;

    if (idx < (long long)D * H * W) {
        int d = idx / (H * W);
        int h = (idx / W) % H;
        int w = idx % W;

        // Removed __syncthreads() here to introduce WAR data race
        add(A[d * H * W + h * W + w], B[d * H * W + h * W + w], C[d * H * W + h * W + w]);
    }
}
