// task: Compute per-sample gradient for float linear regression.
// injection_type: war_data_race

// args:   predictions (float*), targets (float*), gradients (float*), n_samples (int)
// bounds: predictions and targets must be at least n_samples in size; gradients is at most n_samples in size
// launch: one block per sample, one thread per block

extern "C" __global__ void kernel_entry(float* predictions, float* targets, float* gradients, int n_samples) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_samples) return;

    float prediction = predictions[idx];
    float target = targets[idx];
    __syncthreads(); // Removed to introduce WAR race
    float gradient = target - prediction;
    
    gradients[idx] = gradient; // Swap order of read and write
}
