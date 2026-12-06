// task: Batch-wise average pooling along a dimension for float32
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data_in - input data in 4D tensor (N, C, H, W)
// bounds: N > 0, C > 0, H > 0, W > 0, stride > 0, kernel_size > 0
// launch: gridDim.x = ceil(N / blockDim.x), gridDim.y = ceil(C / blockDim.y), 
//        blockDim.x * blockDim.y >= N, blockDim.x * blockDim.y >= C

__device__ float avg_pool(float* data_in, int n, int c, int h, int w, int stride, int kernel_size) {
    int nx = blockIdx.x * blockDim.x + threadIdx.x;
    int ny = blockIdx.y * blockDim.y + threadIdx.y;

    if (nx < n && ny < c) {
        float sum = 0.0f;
        for (int i = 0; i < kernel_size; ++i) {
            for (int j = 0; j < kernel_size; ++j) {
                int x = nx * stride + i;
                int y = ny * stride + j;
                if (x >= 0 && x < h && y >= 0 && y < w) {
                    sum += data_in[n * c * h * w * nx + n * c * h * y + n * c * y + nx];
                }
            }
        }
        return sum / kernel_size / kernel_size;
    } else {
        return 0.0f;
    }
}

extern "C" __global__ void kernel_entry(float* data_in, float* data_out, int n, int c, int h, int w, int stride, int kernel_size) {
    float result = avg_pool(data_in, n, c, h, w, stride, kernel_size);
    int nx = blockIdx.x * blockDim.x + threadIdx.x;
    int ny = blockIdx.y * blockDim.y + threadIdx.y;

    if (nx < n && ny < c) {
        data_out[n * c * nx + ny] = result; // Remove atomic operations
    }
}
