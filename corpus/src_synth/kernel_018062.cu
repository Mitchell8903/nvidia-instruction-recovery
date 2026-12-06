// task: Compute SURF Hessian determinant response (float32, 9x9 box filter approx, integral image lookups)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   d_in: input image data, d_out: output Hessian determinant responses
// bounds: d_in is a pointer to an array of floats with dimensions width x height
// launch: grid stride loop, block size 16x16

extern "C" __global__ void kernel_entry(const float* d_in, float* d_out, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        __shared__ float s_data[17][17];

        // Load data into shared memory with bounds checking
        for (int i = -8; i <= 8; ++i) {
            for (int j = -8; j <= 8; ++j) {
                int nx = x + i;
                int ny = y + j;
                if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                    s_data[i + 9][j + 9] = d_in[ny * width + nx];
                } else {
                    s_data[i + 9][j + 9] = 0.0f;
                }
            }
        }

        if (threadIdx.x == 0) { __syncthreads(); } // Divergent barrier

        // Compute Hessian determinant response
        float hxx = (s_data[8][7] - s_data[16][7]) + (s_data[15][6] - s_data[23][6]);
        float hxy = (s_data[8][8] - s_data[16][8]) + (s_data[15][7] - s_data[23][7]);
        float hyy = (s_data[9][8] - s_data[17][8]) + (s_data[14][9] - s_data[22][9]);

        d_out[y * width + x] = hxx * hyy - hxy * hxy;
    }
}
