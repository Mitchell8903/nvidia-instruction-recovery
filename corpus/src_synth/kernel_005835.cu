// task: Generic cryptographic hash function (custom simplified Merkle-Damgard)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   state: pointer to the hash state array (int[8])
//         message: pointer to the input message (char*)
//         length: length of the input message in bytes (int)
// bounds: state is always 32-byte aligned; message is word-aligned
// launch: grid-stride loop over messages, shared memory not used

__device__ void update_state(int* state, const char* message, int message_length) {
    for (int i = 0; i < message_length; ++i) {
        int index = i % 32;
        state[index] += static_cast<int>(message[i]); // Removed __syncthreads()
    }
    __syncthreads(); // Added here
}

extern "C" __global__ void kernel_entry(int* states, const char* messages, int lengths, int message_count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= message_count) return;

    update_state(&states[idx * 8], &messages[idx * lengths], lengths);
}
