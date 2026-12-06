// task: Fused sparse embedding bag (sum) and ReLU activation for float
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   indices - [B, L] index array of non-negative integers less than E
//         values  - [S] value array
//         offsets - [B+1] offset array for segments
// bounds: B <= 65536, L <= 2048, S >= Offsets[B], E < 65536
// launch: gridDim.x = ceil(B / blockDim.x), blockDim.x <= 256
extern "C" __global__ void kernel_entry(const int* indices, const float* values, const int* offsets, float* output) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= offsets[offsets[0]]) return;

    float sum = 0.0f;
    for (int l = offsets[b]; l <= offsets[b + 1]; ++l) { // Change '<' to '<='
        int idx = indices[l];
        sum += values[idx];
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        output[b] = max(sum, 0.0f);
    }
}
