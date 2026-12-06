// task: Huber loss gradient
// injection_type: war_data_race

// args:   predictions: input predictions (float)
// bounds: predictions is a 1D array with size `n`
// launch: gridDim.x * blockDim.x = n

extern "C" __global__ void kernel_entry(float* predictions, float* targets, float* gradients, int n, float delta) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float error = predictions[idx] - targets[idx];
    if (fabsf(error) < delta) {
        gradients[idx] = error;  // Moved the write here
    } else {
        __syncthreads();  // Added synchronization barrier
        gradients[idx] = delta * ((error > 0) ? 1.0f : -1.0f);
    }
}
