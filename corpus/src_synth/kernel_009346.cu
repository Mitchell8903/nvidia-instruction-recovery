// task: Identify tandem repeats using suffix array properties.
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char *suffix_array, char *text, int n) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= n) return;

    __shared__ char shared_text[256];
    shared_text[threadIdx.x] = text[tid];

    __syncthreads();

    for (int i = 1; i < 10; ++i) {
        const int j = tid + i * blockDim.x;
        if (j >= n) break;

        if (shared_text[threadIdx.x] == text[j]) {
            // Check for tandem repeat
            bool is_tandem = true;
            for (int k = 1; k < i && is_tandem; ++k) {
                if (text[tid + k * blockDim.x] != text[j + k * blockDim.x]) {
                    is_tandem = false;
                }
            }

            if (is_tandem) {
                suffix_array[tid] = i;
                return;
            }
        }
    }

    // No tandem repeat found
    suffix_array[tid] = 0;
}
