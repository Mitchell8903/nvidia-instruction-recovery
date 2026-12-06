// task: Compute population variance for a specific float gene.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: pointer to gene data, n: number of elements in the gene
// bounds: n > 0
// launch: grid-stride loop over all elements

extern "C" __global__ void kernel_entry(float* input, int n) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int gsz = blockDim.x;

    float sum = 0.0f;
    float sum2 = 0.0f;

    for (int i = tid; i < n; i += gsz * bid) {
        sum += input[i];
        sum2 += input[i] * input[i];
    }

    __shared__ float s_sum[128];
    __shared__ float s_sum2[128];

    s_sum[tid] = sum;
    s_sum2[tid] = sum2;

    for (int s = gsz / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_sum[tid] += s_sum[tid + s];
            s_sum2[tid] += s_sum2[tid + s];
        }
        // Removed __syncthreads()
    }

    if (tid == 0) {
        float mean = s_sum[0] / n;
        float var = (s_sum2[0] - n * mean * mean) / (n - 1);
        // Store result or perform further operations here
    }
}
