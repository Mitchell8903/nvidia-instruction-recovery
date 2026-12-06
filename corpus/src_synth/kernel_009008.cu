// task: Populate a sparse suffix tree for common prefixes (int, limited depth, global memory)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* input, int* output, int* indices, int N) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int bdimx = blockDim.x;
    const int gdimx = gridDim.x;

    for (long long i = bid * bdimx + tid; i < N; i += gdimx * bdimx) {
        output[i] = input[i];  // Non-atomic write instead of atomicAdd
        indices[i] = i;       // Non-atomic write instead of atomicExch
    }
}
