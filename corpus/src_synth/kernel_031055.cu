// task: Compute 2D semblance cube, single precision, gather-based
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data: input seismic data as float pointer
// bounds: data is accessed with indices i and j, where 0 <= i < ni and 0 <= j < nj
// launch: block size (16, 16) and grid size (ci, cj) such that ci*bi = ni and cj*bj = nj

__device__ float gather_single(const float* data, int i, int j, int ni, int stride) {
    return data[i * stride + j];
}

extern "C" __global__ void kernel_entry(float* semblance, const float* data1, const float* data2, int ni, int nj, int stride) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i >= ni || j >= nj) return;

    __shared__ float s_data1[16][16];
    __shared__ float s_data2[16][16];

    int tx = threadIdx.x;
    int ty = threadIdx.y;

    s_data1[ty][tx] = gather_single(data1, i, j, ni, stride);
    s_data2[ty][tx] = gather_single(data2, i, j, ni, stride);

    // Remove the syncthreads here
    // __syncthreads();

    float sum = 0.0f;
    for (int di = -3; di <= 3; ++di) {
        for (int dj = -3; dj <= 3; ++dj) {
            int ii = i + di;
            int jj = j + dj;

            if (ii >= ni || jj >= nj) continue;

            float val1 = s_data1[ty + di + 3][tx + dj + 3];
            float val2 = s_data2[ty + di + 3][tx + dj + 3];

            sum += val1 * val2;
        }
    }

    // __syncthreads(); // This barrier is now unnecessary and missing, leading to WAR race

    semblance[i * stride + j] = sum / 49.0f; // 7x7 kernel
}
