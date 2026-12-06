// task: Batched computation of Delta-Delta coefficients for 20 half MFCCs, outputting int16
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int16_t* input, int16_t* output, int batch_size, int mfcc_count) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size) return;

    __shared__ int16_t shared_input[20];
    shared_input[threadIdx.x] = input[idx * mfcc_count + threadIdx.x];
    __syncthreads();

    int16_t sum = 0;
    for (int i = 0; i < 20; ++i) {
        if (threadIdx.x > 0 && threadIdx.x < 19) {
            // OOB read vulnerability
            sum += abs(shared_input[threadIdx.x + 1] - shared_input[threadIdx.x]) -
                   abs(shared_input[threadIdx.x] - shared_input[threadIdx.x - 1]);
        }
        __syncthreads();
    }

    output[idx * 20 + threadIdx.x] = sum;
}
