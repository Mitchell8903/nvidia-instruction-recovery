// task: Depthwise separable convolution, 3x3 kernel, half
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const char* input,
    char* output,
    int width,
    int height,
    int channels,
    float alpha,
    float beta)
{
    long long row = blockIdx.y * blockDim.y + threadIdx.y;
    long long col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= height || col >= width) return;

    __shared__ char shared_input[3][3];

    for (int c = 0; c < channels; ++c)
    {
        long long idx = (row * width + col) * channels + c;
        int r_offset, c_offset;
        float sum = 0.0f;

        // Load neighboring pixels into shared memory
        for (r_offset = -1; r_offset <= 1; ++r_offset)
        {
            for (c_offset = -1; c_offset <= 1; ++c_offset)
            {
                long long neighbor_row = row + r_offset;
                long long neighbor_col = col + c_offset;

                if (neighbor_row < 0 || neighbor_row >= height ||
                    neighbor_col < 0 || neighbor_col >= width)
                {
                    shared_input[r_offset + 1][c_offset + 1] = 0; // Boundary condition
                }
                else
                {
                    shared_input[r_offset + 1][c_offset + 1] = input[idx + (neighbor_row * width + neighbor_col) * channels + c];
                }
            }
        }

        if (threadIdx.x < blockDim.x - 1) { __syncthreads(); } // Divergent barrier

        // Perform convolution using loaded neighbors and kernel parameters
        for (r_offset = -1; r_offset <= 1; ++r_offset)
        {
            for (c_offset = -1; c_offset <= 1; ++c_offset)
            {
                sum += shared_input[r_offset + 1][c_offset + 1] * alpha;
            }
        }

        // Apply bias and output result
        output[idx] = (char)(sum * beta);
    }
}
