// task: Element-wise bitwise AND for int32
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* in1, int* in2, int* out, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // Remove the synchronization barrier
    // __syncthreads();

    out[idx] = in1[idx] & in2[idx];
}
