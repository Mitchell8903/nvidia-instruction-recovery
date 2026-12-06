// task: Optical flow computation (Lucas-Kanade, float images, 5x5 window)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   I1: input image 1, I2: input image 2, u: output horizontal flow, v: output vertical flow
// bounds: I1 and I2 are float arrays of size width*height, u and v are float pointers to output arrays of the same size
// launch: (width/5 + 1) x (height/5 + 1)
extern "C" __global__ void kernel_entry(float const *I1, float const *I2, float *u, float *v, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width / 5 || y >= height / 5) return;

    __shared__ float I1s[25];
    __shared__ float I2s[25];

    int idx = y * width + x;
    I1s[threadIdx.y * 5 + threadIdx.x] = I1[idx];
    I2s[threadIdx.y * 5 + threadIdx.x] = I2[idx];

    if (threadIdx.x == 0 && threadIdx.y == 0) {
        float A[4], B[4];
        float J[2][2];
        float b[2];
        float w[2];
        float JtJ[2][2];
        float Jtb[2];

        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                int idxI1s = ((y + i) * 5 + threadIdx.y + 3) * width + ((x + j) * 5 + threadIdx.x + 3);
                int idxI2s = idxI1s;
                A[0] += I1s[idxI1s];
                A[1] += I1s[idxI1s] * x;
                A[2] += I1s[idxI1s] * y;
                A[3] += I1s[idxI1s] * x * y;

                B[0] += I2s[idxI1s];
                B[1] += I2s[idxI1s] * x;
                B[2] += I2s[idxI1s] * y;
                B[3] += I2s[idxI1s] * x * y;

                J[0][0] += I1s[idxI1s];
                J[0][1] += I1s[idxI1s] * x;
                J[1][0] += I1s[idxI1s] * y;
                J[1][1] += I1s[idxI1s] * x * y;

                b[0] += I2s[idxI1s] - A[0];
                b[1] += I2s[idxI1s] - A[0];
            }
        }

        JtJ[0][0] = J[0][0] + J[0][1] * J[0][1];
        JtJ[0][1] = J[0][1] * J[1][0];
        JtJ[1][0] = JtJ[0][1];
        JtJ[1][1] = J[0][1] * J[0][1] + J[1][1] * J[1][1];

        w[0] = (JtJ[1][1] * b[0] - JtJ[0][1] * b[1]) / (JtJ[0][0] * JtJ[1][1] - JtJ[0][1] * JtJ[1][0]);
        w[1] = (JtJ[0][0] * b[1] - JtJ[0][1] * b[0]) / (JtJ[0][0] * JtJ[1][1] - JtJ[0][1] * JtJ[1][0]);

        u[idx] = w[0];
        v[idx] = w[1];
    }
}
