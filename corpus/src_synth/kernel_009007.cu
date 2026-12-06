// task: Batched comparison of k-mer presence vectors using `__popc` (pairwise similarity)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input1 - device pointer to batch of k-mer presence vectors, input2 - device pointer to second batch of k-mer presence vectors, output - device pointer to store pairwise similarities, batchSize - number of k-mer presence vectors per batch, k - length of each k-mer
// bounds: input1 and input2 must be at least batchSize * (k / 32) floats long, output must be at least batchSize * batchSize floats long, batchSize > 0, k is a multiple of 32
// launch: gridDim.x = (batchSize + blockDim.x - 1) / blockDim.x, blockIdx.x = blockIdx.y = 0

extern "C" __global__ void kernel_entry(float* input1, float* input2, float* output, int batchSize, int k) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x * blockDim.x + tid;

    if (bid >= batchSize * batchSize) return;

    int i = bid / batchSize;
    int j = bid % batchSize;

    unsigned long long sum1 = 0;
    unsigned long long sum2 = 0;
    unsigned long long common = 0;

    for (int m = 0; m < k / 32; ++m) {
        unsigned int v1 = __ldg(&input1[i * (k / 32) + m]);
        unsigned int v2 = __ldg(&input2[j * (k / 32) + m]);

        sum1 += __popc(v1);
        sum2 += __popc(v2);

        common += __popc(v1 & v2);
    }

    // Remove the if (threadIdx.x == 0) guard and make all threads write to the same address
    output[bid] = static_cast<float>(common) / sqrt(static_cast<float>(sum1 * sum2));
}
