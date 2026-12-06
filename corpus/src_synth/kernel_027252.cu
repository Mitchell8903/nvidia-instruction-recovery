// task: Perform 4x4 Forward Integer DCT (H.264 style, int)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in: Input 4x4 integer DCT coefficients, out: Output 4x4 integer DCT coefficients
// bounds: The input array must be at least 16 elements long.
// launch: The grid and block sizes should be such that the total number of threads equals 16.

__device__ void dct2D(int *in, int *out) {
    __shared__ int s_in[4][4];
    __shared__ int s_out[4][4];

    int row = threadIdx.y + blockIdx.y * blockDim.y;
    int col = threadIdx.x + blockIdx.x * blockDim.x;

    if (row < 4 && col < 4) {
        s_in[row][col] = in[row * 4 + col];
    }
    __syncthreads();

    for (int k = 0; k < 4; ++k) {
        int a = s_in[0][k];
        int b = s_in[1][k];
        int c = s_in[2][k];
        int d = s_in[3][k];

        s_out[0][k] = (a + b + c + d);
        s_out[1][k] = (a - b + c - d);
        s_out[2][k] = (a + b - c - d);
        s_out[3][k] = (a - b - c + d);

        int e = s_in[k][0];
        int f = s_in[k][1];
        int g = s_in[k][2];
        int h = s_in[k][3];

        s_out[k][0] = (e + f + g + h); // OOB READ: changed from s_in[k+1][0]
        s_out[k][1] = (e - f + g - h);
        s_out[k][2] = (e + f - g - h);
        s_out[k][3] = (e - f - g + h);
    }

    __syncthreads();

    if (row < 4 && col < 4) {
        out[row * 4 + col] = s_out[row][col];
    }
}

extern "C" __global__ void kernel_entry(int *in, int *out) {
    dct2D(in, out);
}
