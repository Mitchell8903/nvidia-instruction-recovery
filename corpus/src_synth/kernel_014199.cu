// task: 2D forward Db2 DWT row-wise on float data (out-of-place)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data: input data, out: output data, N: width of the image, M: height of the image
// bounds: 0 <= x < N, 0 <= y < M
// launch: (N/2 + 1) x M

__device__ float db2(float a, float b, float c, float d) {
    return 0.5f * (a - b - c + d);
}

extern "C" __global__ void kernel_entry(const float* data, float* out, int N, int M) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y;

    if (x < N && y < M) {
        // Perform DWT on the row
        int i = 0;
        while (i + 1 < N) {
            out[y * N + x] = db2(data[y * N + i], data[y * N + i + 1], data[y * N + N - i - 1], data[y * N + N - i]);
            i += 2;
        }
    }
}
