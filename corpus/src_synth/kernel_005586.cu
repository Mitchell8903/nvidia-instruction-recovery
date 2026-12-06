// task: AES-256 CFB mode encryption N blocks (128-bit feedback, in-place)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char *input, char *output, char *key_schedule, int num_blocks) {
    const int block_size = blockDim.x;
    const int grid_size = gridDim.x * blockDim.x;
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= num_blocks) return;

    char feedback[16];
    __shared__ char s_feedback[16];

    // Initialize shared memory
    for (int i = 0; i < 16; ++i) {
        s_feedback[i] = 0;
    }
    __syncthreads();

    for (int j = 0; j <= num_blocks; ++j) { // Out-of-bounds READ
        if (idx == 0) {
            feedback[0] = key_schedule[j * 16 + 0];
            feedback[1] = key_schedule[j * 16 + 1];
            feedback[2] = key_schedule[j * 16 + 2];
            feedback[3] = key_schedule[j * 16 + 3];
            feedback[4] = key_schedule[j * 16 + 4];
            feedback[5] = key_schedule[j * 16 + 5];
            feedback[6] = key_schedule[j * 16 + 6];
            feedback[7] = key_schedule[j * 16 + 7];
            feedback[8] = key_schedule[j * 16 + 8];
            feedback[9] = key_schedule[j * 16 + 9];
            feedback[10] = key_schedule[j * 16 + 10];
            feedback[11] = key_schedule[j * 16 + 11];
            feedback[12] = key_schedule[j * 16 + 12];
            feedback[13] = key_schedule[j * 16 + 13];
            feedback[14] = key_schedule[j * 16 + 14];
            feedback[15] = key_schedule[j * 16 + 15];
        }
        __syncthreads();

        for (int i = 0; i < 16; ++i) {
            output[idx * 16 + i] = input[idx * 16 + i] ^ feedback[i];
        }

        // Update feedback
        for (int i = 0; i < 16; ++i) {
            s_feedback[i] = feedback[i];
        }
        __syncthreads();

        for (int i = 0; i < 16; ++i) {
            feedback[(i + 1) % 16] = key_schedule[j * 16 + i];
        }

        for (int i = 0; i < 16; ++i) {
            feedback[i] ^= s_feedback[(i - 1 + 16) % 16];
        }
    }
}
