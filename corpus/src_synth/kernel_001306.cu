// task: Calculate GRU update gate gradients (d_z_t, d_W_xz, d_W_hz, d_b_z) for float32.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x_t (input gate values), h_t (previous hidden state), z_t (update gate values), W_xz (input to update gate weights), W_hz (hidden to update gate weights), b_z (update gate bias), d_z_t (gradient of update gate values), d_W_xz (gradient of input to update gate weights), d_W_hz (gradient of hidden to update gate weights), d_b_z (gradient of update gate bias)
// bounds: x_t, h_t have dimensions [batch_size, input_dim], W_xz, W_hz have dimensions [input_dim, hidden_dim], z_t has dimensions [batch_size, hidden_dim], b_z has dimensions [hidden_dim], d_z_t, d_W_xz, d_W_hz, d_b_z have appropriate dimensions
// launch: grid stride loop over batch_size

extern "C" __global__ void kernel_entry(const float* x_t, const float* h_t, float* z_t, const float* W_xz, const float* W_hz, const float* b_z, float* d_z_t, float* d_W_xz, float* d_W_hz, float* d_b_z) {
    const int batch_size = gridDim.x * blockDim.x;
    const int input_dim = blockIdx.y * blockDim.y + threadIdx.y;
    const int hidden_dim = blockIdx.z * blockDim.z + threadIdx.z;

    if (input_dim >= input_dim || hidden_dim >= hidden_dim) return;

    for (long long i = blockIdx.x * blockDim.x + threadIdx.x; i < batch_size; i += gridDim.x * blockDim.x) {
        const float* x_t_i = &x_t[i * input_dim];
        const float* h_t_i = &h_t[i * hidden_dim];
        float* z_t_i = &z_t[i * hidden_dim];
        const float* W_xz_i = &W_xz[input_dim * hidden_dim];
        const float* W_hz_i = &W_hz[hidden_dim * hidden_dim];
        float* d_z_t_i = &d_z_t[i * hidden_dim];
        float* d_W_xz_i = &d_W_xz[input_dim * hidden_dim];
        float* d_W_hz_i = &d_W_hz[hidden_dim * hidden_dim];
        float* d_b_z_i = &d_b_z[hidden_dim];

        float d_z_t_sum = 0.0f;

        for (int j = 0; j < hidden_dim; ++j) {
            const float x_t_j = x_t_i[j];
            const float h_t_j = h_t_i[j];
            const float W_xz_j = W_xz_i[j * input_dim + input_dim]; // OOB read here
            const float W_hz_j = W_hz_i[j * hidden_dim + j];
            const float d_z_t_j = d_z_t_i[j];

            float z_t_j = z_t_i[j];

            // Backpropagation through tanh
            float tanh_prime_z_t_j = 1.0f - z_t_j * z_t_j;
            float d_z_t_sum_j = d_z_t_j * tanh_prime_z_t_j;

            // Update gradients
            d_W_xz_i[j * input_dim + input_dim] += x_t_j * d_z_t_sum_j;
            d_W_hz_i[j * hidden_dim + j] += h_t_j * d_z_t_sum_j;
            d_b_z_i[j] += d_z_t_sum_j;

            // Accumulate for grid stride loop
            d_z_t_sum += d_z_t_sum_j;
        }

        // Update z_t for grid stride loop
        z_t_i[0] = 1.0f - tanh(d_z_t_sum);
    }
}
