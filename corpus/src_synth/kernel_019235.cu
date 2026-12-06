// task: SGM path aggregation (float, vertical B->T, P1/P2 from constant memory)
// injection_type: oob_write

extern "C" __global__ void kernel_entry(float* g_in, float* g_out, const float* c_P1, const float* c_P2) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    float sum = 0.0f;
    for (int i = 0; i <= blockDim.x; ++i) { // Change to allow out-of-bounds access
        long long in_idx = idx + i;
        if (in_idx >= gridDim.x * blockDim.x) break;

        float value = g_in[in_idx];
        sum += value * c_P1[i] + c_P2[i];
    }

    __shared__ float s_sum[32]; // Assuming blockDim.x <= 32
    int tid = threadIdx.x;
    s_sum[tid] = sum;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_sum[tid] += s_sum[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        g_out[idx] = s_sum[0];
    }
}
