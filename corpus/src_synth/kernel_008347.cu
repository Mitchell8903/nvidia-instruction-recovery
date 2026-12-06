// task: 3x3 Median filter `int16` out-of-place
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ int16_t median(int16_t a, int16_t b, int16_t c, int16_t d, int16_t e, int16_t f, int16_t g, int16_t h, int16_t i) {
    int16_t arr[9] = {a, b, c, d, e, f, g, h, i};
    for (int j = 0; j < 9 - 1; ++j) {
        for (int k = j + 1; k < 9; ++k) {
            if (arr[j] > arr[k]) {
                int16_t temp = arr[j];
                arr[j] = arr[k];
                arr[k] = temp;
            }
        }
    }
    return arr[4];
}

extern "C" __global__ void kernel_entry(int16_t* input, int16_t* output, int M, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * N) return;

    int row = idx / N;
    int col = idx % N;

    if (row < 2 || row >= M - 2 || col < 2 || col >= N - 2) {
        output[idx] = input[idx];
        return;
    }

    int16_t a = input[(row - 2) * N + (col - 2)];
    int16_t b = input[(row - 2) * N + (col - 1)];
    int16_t c = input[(row - 2) * N + col];
    int16_t d = input[(row - 1) * N + (col - 2)];
    int16_t e = input[(row - 1) * N + (col - 1)];
    int16_t f = input[(row - 1) * N + col];
    int16_t g = input[row * N + (col - 2)];
    int16_t h = input[row * N + (col - 1)];
    int16_t i = input[row * N + col];

    // Injected WAW data race
    output[idx] = e;  // Plain non-atomic write instead of atomic operation

}
