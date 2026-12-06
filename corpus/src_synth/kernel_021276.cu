// task: Update MCTS child selection probabilities using temperature scaling (float)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* probabilities, float temperature, int numChildren) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (index <= numChildren) { // Change '<' to '<='
        probabilities[index] = exp(probabilities[index] / temperature);
    }
}
