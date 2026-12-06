// task: Apply Dropout mask to RNN hidden state (h_t) for float32.
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* h_t,       // input hidden state of RNN (input/output)
    const float* mask,  // dropout mask with the same shape as h_t
    int seq_len,        // sequence length
    int batch_size      // batch size
) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(seq_len * batch_size)) {
        h_t[idx] = mask[idx];  // WAW data race introduced here
    }
}
