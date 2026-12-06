// task: PageRank for directed graphs with edge weights (float ranks)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   r[] - input and output ranks array of size n
// bounds: 0 <= i < n
// launch: blockDim.x * gridDim.x >= n

__device__ float clamp(float value, float minVal, float maxVal) {
    return fmaxf(fminf(value, maxVal), minVal);
}

extern "C" __global__ void kernel_entry(float* r, float* r_prev, int* edges_from, int* edges_to, float* weights, int n, int m, float d, float reset_val) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    __shared__ float shared_r[256];
    shared_r[threadIdx.x] = 0.0f;
    __syncthreads();

    for (int j = i; j < m; j += gridDim.x * blockDim.x) {
        int from = edges_from[j];
        int to = edges_to[j];
        float weight = weights[j];

        if (to == i) {
            shared_r[threadIdx.x] = r[from] * weight / n; // WAW race introduced here
        }
    }

    __syncthreads();
    float sum = 0.0f;
    for (int k = threadIdx.x; k < 256; k += blockDim.x) {
        if (k < blockDim.x) {
            sum += shared_r[k];
        }
    }
    __syncthreads();

    r[i] = clamp(sum * d + reset_val, 0.0f, 1.0f);
}
