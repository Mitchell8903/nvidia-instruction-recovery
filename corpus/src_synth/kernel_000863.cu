// task: Adaptive Average pooling 2D, NCHW, float32.
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int N, int C, int H, int W, int h_out, int w_out) {
    int n = blockIdx.z * blockDim.z + threadIdx.z;
    if (n >= N) return;

    for (int c = blockIdx.y * blockDim.y + threadIdx.y; c < C; c += blockDim.y * gridDim.y) {
        if (c >= C) continue;

        for (int h_out_idx = blockIdx.x * blockDim.x + threadIdx.x; h_out_idx < h_out; h_out_idx += blockDim.x * gridDim.x) {
            int h_in_start = h_out_idx * H / h_out;
            int h_in_end = min((h_out_idx + 1) * H / h_out, H);

            for (int w_out_idx = blockIdx.x * blockDim.x + threadIdx.x; w_out_idx < w_out; w_out_idx += blockDim.x * gridDim.x) {
                int w_in_start = w_out_idx * W / w_out;
                int w_in_end = min((w_out_idx + 1) * W / w_out, W);

                float sum = 0.0f;
                int count = 0;

                for (int h = h_in_start; h < h_in_end; ++h) {
                    for (int w = w_in_start; w < w_in_end; ++w) {
                        int in_idx = n * C * H * W + c * H * W + h * W + w;
                        sum += input[in_idx];
                        count++;
                    }
                }

                if (count > 0) {
                    float avg = sum / count;
                    int out_idx = n * C * h_out * w_out + c * h_out * w_out + h_out_idx * w_out + w_out_idx;
                    output[out_idx] = avg;
                } else {
                    int out_idx = n * C * h_out * w_out + c * h_out * w_out + h_out_idx * w_out + w_out_idx;
                    output[out_idx] = 0.0f; // Handle division by zero
                }
            }
        }
    }

    __syncthreads(); // Introduce barrier divergence: not all threads reach this point if threadIdx.x < N
}
