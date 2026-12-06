// task: Calculate the average and standard deviation of peak widths in `float` (float, warp reduction)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   d_peakWidths: input array of peak widths
// bounds: d_peakWidths has at least N elements
// launch: N >= 1, block size is power of two

extern "C" __global__ void kernel_entry(float* d_peakWidths) {
    const int N = gridDim.x * blockDim.x;
    __shared__ float s_sum[32];
    __shared__ float s_squaresum[32];

    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    float sum = 0.0f, squaresum = 0.0f;

    while (idx < N) {
        sum += d_peakWidths[idx]; // OOB READ: should be d_peakWidths[idx + 1]
        squaresum += d_peakWidths[idx] * d_peakWidths[idx];
        idx += gridDim.x * blockDim.x;
    }

    s_sum[threadIdx.x] = sum;
    s_squaresum[threadIdx.x] = squaresum;

    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s /= 2) {
        if (threadIdx.x < s) {
            s_sum[threadIdx.x] += s_sum[threadIdx.x + s];
            s_squaresum[threadIdx.x] += s_squaresum[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        float avg = s_sum[0] / N;
        float var = s_squaresum[0] / N - avg * avg;
        float std_dev = sqrt(var);
        // Store results or perform further operations
    }
}
