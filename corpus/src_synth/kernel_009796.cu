// task: Generate a reduced protein sequence by removing redundant segments (char, string compression)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   inputSequence: char pointer to the input protein sequence
//         inputLength: length of the input protein sequence
//         outputBuffer: char pointer to the output buffer for compressed sequence
// bounds: inputLength is a positive integer
// launch: grid stride loop, block size should be 256
extern "C" __global__ void kernel_entry(const char* inputSequence, int inputLength, char* outputBuffer) {
    const int threadId = threadIdx.x + blockIdx.x * blockDim.x;
    if (threadId >= inputLength) return;

    char currentChar = inputSequence[threadId];
    int outputIndex = 0;

    for (int i = threadId; i < inputLength; i += blockDim.x * gridDim.x) {
        if (inputSequence[i] == currentChar && i + 1 < inputLength && inputSequence[i + 1] == currentChar) {
            continue;
        }
        outputBuffer[outputIndex++] = currentChar;
        currentChar = inputSequence[i];
    }

    // Ensure the last character is written
    if (threadId == 0) {
        outputBuffer[outputIndex] = '\0';
    }

    __syncthreads();  // Injected barrier-divergence bug
}
