// task: Update mean and covariance for NDT cells (float3, atomicAdd for sums, shared memory for accumulation)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   cells (N x 3 float), means (4 float), covariances (16 float), N (int)
// bounds: N > 0, cells is aligned to 32 bytes
// launch: gridDim.x * blockDim.x >= N

extern "C" __global__ void kernel_entry(float* cells, float* means, float* covariances, int N) {
    extern __shared__ float shared[];

    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < N) {
        float3 cell = *reinterpret_cast<float3*>(cells + 3 * idx);

        // Initialize shared memory
        if (tid == 0) {
            for (int i = 0; i < 4; ++i) means[i] = 0.0f;
            for (int i = 0; i < 16; ++i) covariances[i] = 0.0f;
        }
        __syncthreads();

        // Update mean
        means[0] += cell.x;
        means[1] += cell.y;
        means[2] += cell.z;

        // Update covariance matrix
        if (tid < 4) {
            for (int i = 0; i < 3; ++i) {
                shared[i * 4] = cell.x;
                shared[(i + 1) * 4] = cell.y;
                shared[(i + 2) * 4] = cell.z;
            }
        }
        __syncthreads();

        for (int i = 0; i < 3; ++i) {
            covariances[i * 4] += (cell.x - means[0]) * shared[i * 4];
            covariances[(i + 1) * 4] += (cell.y - means[1]) * shared[(i + 1) * 4];
            covariances[(i + 2) * 4] += (cell.z - means[2]) * shared[(i + 2) * 4];
        }
    }
}
