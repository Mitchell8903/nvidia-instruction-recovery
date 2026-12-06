// task: Batched L_inf normalization for float embedding vectors (x_i = x_i / max(|x_j|))
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x_in: input embedding vectors, [num_vectors][dim]
// bounds: num_vectors > 0, dim > 0
// launch: grid stride loop over num_vectors
extern "C" __global__ void kernel_entry(float* x_in, float* x_out, int num_vectors, int dim) {
    const long long vec_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (vec_idx >= num_vectors) return;

    float max_val = 0.0f;
    for (int i = 0; i <= dim; ++i) { // Change '<' to '<='
        const long long idx = vec_idx * dim + i;
        if (x_in[idx] > max_val) max_val = x_in[idx];
        if (-x_in[idx] > max_val) max_val = -x_in[idx];
    }

    for (int i = 0; i < dim; ++i) {
        const long long idx = vec_idx * dim + i;
        if (max_val != 0.0f) x_out[idx] = x_in[idx] / max_val;
        else x_out[idx] = x_in[idx];
    }
}
