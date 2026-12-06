// task: Compute GRU update gate for half using shared memory to cache W_xz * x_t.
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* W_xz,       // weights for input gate
    const float* x_t,        // input data at time t
    float* z_t,             // output (update gate) at time t
    int N,                  // number of elements in x_t and z_t
    int hidden_size         // size of each element in x_t and z_t
)
{
    __shared__ float W_xz_cache[256]; // Shared memory for caching W_xz

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < N) {
        // Load W_xz into shared memory
        if (tid < hidden_size) {
            W_xz_cache[tid] = W_xz[i * hidden_size + tid];
        }
        // __syncthreads();  Removed the synchronization barrier here

        // Perform the matrix-vector multiplication z_t[i] = tanh(W_xz * x_t)
        float sum = 0.0f;
        for (int j = 0; j < hidden_size; ++j) {
            sum += W_xz_cache[j] * x_t[i * hidden_size + j];
        }
        z_t[i] = tanh(sum);
    }
}
