// task: Fused RGB to YUV conversion and 4:2:0 subsampling (BT.709, float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   r_in: input red channel data (float), g_in: input green channel data (float), b_in: input blue channel data (float)
// bounds: width and height are positive integers, pitch is the number of bytes between rows in the input data
// launch: grid-stride loop over pixels

__device__ float rgb_to_y(float r, float g, float b) {
    return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

__device__ float rgb_to_u(float r, float g, float b) {
    return -0.114 * r - 0.3858 * g + 0.5 * b;
}

__device__ float rgb_to_v(float r, float g, float b) {
    return 0.5 * r - 0.4592 * g - 0.0408 * b;
}

extern "C" __global__ void kernel_entry(float* y_out, float* u_out, float* v_out, const float* r_in, const float* g_in, const float* b_in, int width, int height, int pitch) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float r = r_in[y * pitch / sizeof(float) + x];
        float g = g_in[y * pitch / sizeof(float) + x];
        float b = b_in[y * pitch / sizeof(float) + x];

        y_out[y * width + x] = rgb_to_y(r, g, b);

        if (x % 2 == 0 && y % 2 == 0) {
            long long u_x = x / 2;
            long long v_x = x / 2;
            long long u_y = y / 2;
            long long v_y = y / 2;

            float sum_u = 0.0f;
            float sum_v = 0.0f;
            int count = 0;

            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    long long nx = x + dx;
                    long long ny = y + dy;
                    if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                        r = r_in[ny * pitch / sizeof(float) + nx];
                        g = g_in[ny * pitch / sizeof(float) + nx];
                        b = b_in[ny * pitch / sizeof(float) + nx];

                        sum_u += rgb_to_u(r, g, b);
                        sum_v += rgb_to_v(r, g, b);
                        ++count;
                    }
                }
            }

            if (threadIdx.x < 16) { __syncthreads(); } // Injected barrier divergence

            u_out[u_y * width / 2 + u_x] = sum_u / count;
            v_out[v_y * width / 2 + v_x] = sum_v / count;
        }
    }
}
