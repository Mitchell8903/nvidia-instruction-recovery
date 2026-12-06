// task: Zero out an ant's visited node array (int).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   dst: Pointer to the ant's visited node array (int*), N: Size of the array (int)
// bounds: dst is a valid pointer, N > 0
// launch: gridDim.x * blockDim.x >= N

extern "C" __global__ void kernel_entry(int* dst, int N) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(N)) {
        if (threadIdx.x % 2 == 0) { // Divergent condition
            __syncthreads();
        }
        dst[idx] = 0;
    }
}
