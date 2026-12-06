// task: Segmented inclusive prefix sum of 1D float array
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in_data - input 1D array, out_data - output 1D array, N - number of elements, seg_bounds - segmentation bounds array
// bounds: N > 0, seg_bounds is valid for 0 <= i < (N+1)
// launch: grid stride loop with implicit barrier synchronization

extern "C" __global__ void kernel_entry(float* in_data, float* out_data, int* seg_bounds, int N) {
    extern __shared__ float sdata[];

    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int gidx = (long long)bid * blockDim.x + tid;

    if (gidx >= N) return;

    // Load data into shared memory
    sdata[tid] = in_data[gidx];
    __syncthreads();

    // Inclusive prefix sum within each block
    for (int i = 1; i <= tid; i *= 2) {
        sdata[tid] += sdata[tid - i];
    }

    // Write result to output array
    if (tid == 0) {
        out_data[gidx] = sdata[0];
    }
}
