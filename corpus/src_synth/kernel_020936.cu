// task: Weighted moving average update for EMA (Y = alpha*X + (1-alpha)*Y)
// injection_type: waw_data_race

// args:   X - input value; Y - previous EMA value; alpha - smoothing factor; write_back - output pointer to store updated EMA
// bounds: 0 <= alpha < 1, grid size matches block size, all inputs are floats
// launch: one thread per grid

extern "C" __global__ void kernel_entry(float X, float Y, float alpha, float* write_back) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= 1) {
        return;
    }

    __shared__ float shared_Y[1];
    shared_Y[threadIdx.x] = Y;
    __syncthreads();

    // Injected vulnerability: plain non-atomic write instead of atomicAdd
    write_back[idx] = alpha * X + (1 - alpha) * shared_Y[threadIdx.x];
}
