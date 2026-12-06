// task: Construct ant path with double probabilities using shared memory for local visibility
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   prob: double* - input probability matrix
//         out:  double* - output ant paths
// bounds: rows and cols are positive integers
// launch: grid-stride loop with equal-sized blocks

extern "C" __global__ void kernel_entry(const double* __restrict__ prob, double* __restrict__ out, int rows, int cols) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * cols) return;

    extern __shared__ double shared_prob[];
    int s_idx = threadIdx.x;
    shared_prob[s_idx] = prob[idx];
    __syncthreads();

    double max_prob = -1.0;
    for (int j = 0; j < cols; ++j) {
        if (shared_prob[j] > max_prob) {
            max_prob = shared_prob[j];  // WAW race here
        }
    }

    out[idx] = max_prob;
}
