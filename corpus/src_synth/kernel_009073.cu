// task: Banded NW using `char` for trace directions to minimize global memory traffic (int, DNA)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A: input matrix A of size MxN, B: input matrix B of size NxM, M: number of rows in A, N: number of columns in A and B
// bounds: 0 <= i < M, 0 <= j < N
// launch: gridDim.x = (M + blockDim.x - 1) / blockDim.x, gridDim.y = (N + blockDim.y - 1) / blockDim.y
extern "C" __global__ void kernel_entry(char* A, char* B, int M, int N, int band_width, char* trace_dir) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= M || y >= N) return;

    char* a = A + x * M + y - band_width;
    char* b = B + y * M + x - band_width;
    char* t = trace_dir + x * M + y - band_width;

    __shared__ char sad[17];
    __shared__ char dir[17];

    int i, j, k, d;
    for (k = 0; k < band_width + 1; ++k) {
        if (x == k && y == k) {
            // Introduced non-atomic write instead of atomicAdd
            sad[k] = 0;
            dir[k] = 0;
        } else if (x == k) {
            // Introduced non-atomic write instead of atomicAdd
            sad[k] = M * N;
            dir[k] = -1;
        } else if (y == k) {
            // Introduced non-atomic write instead of atomicAdd
            sad[k] = M * N;
            dir[k] = -2;
        } else {
            int left = sad[k-1];
            int up   = sad[k];
            int diag = sad[k-1] + 1;

            if (a[k - x + band_width] == b[k - y + band_width]) {
                diag -= 1;
            }

            d = min(min(left, up), diag);
            // Introduced non-atomic write instead of atomicAdd
            sad[k] = d;
            dir[k] = (d == left) ? -1 : ((d == up) ? -2 : -3);
        }
    }

    __syncthreads();

    if (x > 0 && y > 0 && x < M && y < N) {
        int best_d = M * N;
        char best_dir = 0;

        for (k = max(0, y - 1); k <= min(band_width, y + 1); ++k) {
            if (sad[k] < best_d) {
                best_d = sad[k];
                best_dir = dir[k];
            } else if (sad[k] == best_d && dir[k] > best_dir) {
                best_dir = dir[k];
            }
        }

        // Removed the if (threadIdx.x == 0) guard
        t[0] = best_dir;
    }
}
