// task: Direct 2D convolution, NCHW, float32, shared memory tiling.
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* weight, float* output, int n, int c, int h, int w, int k, int r, int s) {
    const int batch = blockIdx.z;
    const int out_c = blockIdx.y * blockDim.y + threadIdx.y;
    const int out_h = blockIdx.x * blockDim.x + threadIdx.x;

    if (out_c >= c || out_h >= n * h / r) return;

    float sum = 0.0f;
    __shared__ float s_input[32][32];
    __shared__ float s_weight[16][16];

    for (int c_off = 0; c_off < k; ++c_off) {
        int in_c = out_c * r + c_off;
        if (in_c >= c) continue;

        int input_offset = batch * n * h * w + (out_h * r + threadIdx.y) * w + (in_c * s + threadIdx.x);
        if ((out_h * r + threadIdx.y < n * h / r) && (in_c * s + threadIdx.x < w)) {
            s_input[threadIdx.y][threadIdx.x] = input[input_offset];
        } else {
            s_input[threadIdx.y][threadIdx.x] = 0.0f;
        }
        // Removed __syncthreads()

        int weight_offset = c_off * k * r * s + (threadIdx.y * r + threadIdx.x) % s * k + (threadIdx.y * r + threadIdx.x) / s;
        if ((threadIdx.y * r + threadIdx.x < s * r)) {
            s_weight[threadIdx.y][threadIdx.x] = weight[weight_offset];
        } else {
            s_weight[threadIdx.y][threadIdx.x] = 0.0f;
        }
        __syncthreads();

        for (int y = 0; y < r; ++y) {
            for (int x = 0; x < s; ++x) {
                sum += s_input[y + threadIdx.y][x + threadIdx.x] * s_weight[y][x];
            }
        }
    }

    int output_offset = batch * c * n * h / r + out_h * w + out_c;
    if (out_h < n * h / r) {
        output[output_offset] = sum;
    }
}
