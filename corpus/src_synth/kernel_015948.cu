// task: Perform 3D volume average of cloud water content using shared memory for sub-blocks (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input_volume: input 3D volume of cloud water content (float)
// bounds: input_volume is a cube with dimensions [N][N][N]
// launch: grid size = (ceil(N/BSZ), ceil(N/BSZ), 1); block size = BSZ
#define BSZ 8

__device__ float average(float *volume, int N, int x, int y, int z) {
    __shared__ float s_volume[BSZ][BSZ][BSZ];
    float sum = 0.0f;
    int i = x + threadIdx.x;
    int j = y + threadIdx.y;
    int k = z + threadIdx.z;

    if (i < N && j < N && k < N) {
        s_volume[threadIdx.x][threadIdx.y][threadIdx.z] = volume[i * N * N + j * N + k];
        __syncthreads();

        for (int xi = 0; xi < BSZ; ++xi) {
            for (int yj = 0; yj < BSZ; ++yj) {
                for (int zk = 0; zk < BSZ; ++zk) {
                    int idx = (i + xi) * N * N + (j + yj) * N + k + zk;
                    if (idx < N * N * N) {
                        sum += s_volume[xi][yj][zk];
                    }
                }
            }
        }
    }

    return sum;
}

extern "C" __global__ void kernel_entry(float *input_volume, float *output_average, int N) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < N && y < N) {
        float avg = average(input_volume, N, x, y, 0);
        atomicAdd(output_average + x * N + y, avg / (N * N));
    }
}
