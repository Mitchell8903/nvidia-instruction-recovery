// task: Generate a list of theoretical fragment ions including double neutral losses (float, combinatorial losses)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int num_elements) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    // Initialize shared memory
    __shared__ float shared_input[256];
    shared_input[threadIdx.x] = input[idx];
    __syncthreads();

    // Compute double neutral losses
    int loss_count = 0;
    for (int i = 1; i <= 10; ++i) {
        if (idx - i >= 0 && idx + i < num_elements) {
            float loss = shared_input[threadIdx.x] * (float)i / (float)(i * 2);
            output[idx * 11 + loss_count] = loss;
            loss_count++;
        }
    }

    // Introduce barrier divergence
    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }
}
