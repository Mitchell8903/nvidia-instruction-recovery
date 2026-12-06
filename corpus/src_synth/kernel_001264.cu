// task: Compute LSTM hidden state (h_t = o_t * tanh(c_t)) for double.
// injection_type: raw_data_race

// args:   h_t: output hidden state, o_t: output gate, c_t: cell state
// bounds: 0 <= t < T, where T is the sequence length
// launch: gridDim.x = (T + blockDim.x - 1) / blockDim.x

extern "C" __global__ void kernel_entry(double* h_t, const double* o_t, const double* c_t, int T) {
    long long t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T) return;

    // Initialize shared memory
    __shared__ double s_o_t[256];
    __shared__ double s_c_t[256];

    // Load data into shared memory
    int idx = threadIdx.x;
    if (idx < 256 && t + idx < T) {
        s_o_t[idx] = o_t[t + idx];
        s_c_t[idx] = c_t[t + idx];
    }

    // Compute tanh(c_t)
    double tanh_c_t;
    if (idx < 256 && t + idx < T) {
        double x = s_c_t[idx];
        double exp_x = exp(x);
        double exp_neg_x = exp(-x);
        tanh_c_t = (exp_x - exp_neg_x) / (exp_x + exp_neg_x);
    }

    // Compute h_t = o_t * tanh(c_t)
    if (idx < 256 && t + idx < T) {
        h_t[t + idx] = s_o_t[idx] * tanh_c_t;
    }
}
