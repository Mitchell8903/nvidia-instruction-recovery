// task: Generic key schedule generation (input key, round constants, N rounds)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   key: input key array of 4 bytes, rc: round constants array of N*4 bytes, rounds: number of rounds
// bounds: key must be at least 4 bytes long, rc must have enough space for N*4 bytes, rounds > 0
// launch: gridDim.x * blockDim.x >= rounds

__device__ void schedule_round(char* state, const char* round_const) {
    for (int i = 0; i < 4; ++i) {
        state[i] ^= round_const[i];
    }
}

extern "C" __global__ void kernel_entry(const char* key, const char* rc, int rounds, char* output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < rounds) {
        char state[4];
        for (int i = 0; i < 4; ++i) {
            state[i] = key[i];
        }
        schedule_round(state, rc + idx * 4);
        // Removed __syncthreads()
        for (int i = 0; i < 4; ++i) {
            output[idx * 4 + i] = state[i];
        }
    }
}
