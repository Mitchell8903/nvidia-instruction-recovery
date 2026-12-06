// task: Calculate operational VaR (double, from simulated losses, percentile)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   double* losses - pointer to array of simulated losses
// bounds: losses is a valid pointer, losses points to an array of size num_losses * window_size
// launch: at least one block with enough threads to cover all elements in the array

extern "C" __global__ void kernel_entry(double* losses, double* result, int num_losses, int window_size, double percentile) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < num_losses * window_size) {
        double sorted_loss = losses[index];
        // Perform a simple selection sort to find the k-th smallest element
        for (int i = 0; i < window_size - 1; ++i) {
            for (int j = i + 1; j <= window_size; ++j) { // Out-of-bounds read here
                if (sorted_loss > losses[index + j]) {
                    double temp = sorted_loss;
                    sorted_loss = losses[index + j];
                    losses[index + j] = temp;
                }
            }
        }
        result[index / window_size] += sorted_loss;
    }
}
