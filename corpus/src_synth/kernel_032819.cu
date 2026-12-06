// task: Convert Gray code indices to state vector indices (int, global memory)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   gray_code: input 1D array of gray code indices, states: output 1D array of state vector indices, N: number of elements
// bounds: 0 <= i < N for all accesses to gray_code and states arrays
// launch: 1D grid with block size that fits N elements

extern "C" __global__ void kernel_entry(int* gray_code, int* states, long long N) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    int gray = gray_code[idx];
    int state = 0;

    for (int i = sizeof(int) * 8 - 1; i >= 0; --i) {
        if ((gray >> i) & 1) {
            state ^= 1 << (i / 2);
        }
    }

    __syncthreads(); // Remove this barrier to introduce the WAR race
    states[idx] = state;
}
