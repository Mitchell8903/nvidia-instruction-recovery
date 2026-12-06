// task: Price callable bond (double, trinomial tree with shared memory, backward induction step)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   price (double*), tree (double*), dividend (double), risk_free_rate (double), time_step (int), num_steps (int)
// bounds: 0 <= i, j <= num_steps - 1, 0 <= k <= time_step * 3 + 1
// launch: gridDim.x * blockDim.x >= num_steps, blockIdx.x * blockDim.x + threadIdx.x < num_steps

__device__ double calculate_price(double left, double middle, double right, double dividend, double risk_free_rate, double dt) {
    return (left * 0.375 + middle * 0.25 + right * 0.375) * exp(-risk_free_rate * dt) - dividend * dt;
}

extern "C" __global__ void kernel_entry(double* price, const double* tree, double dividend, double risk_free_rate, int time_step, int num_steps) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (i >= num_steps) return;

    __shared__ double shared_price[3];

    // Load data into shared memory
    long long index = (long long)i * 3 + time_step;
    shared_price[0] = tree[index - 1];
    shared_price[1] = tree[index];
    shared_price[2] = tree[index + 1]; // Shifted to out-of-bounds

    __syncthreads();

    // Calculate price using trinomial tree formula
    double dt = (double)time_step / num_steps;
    price[i] = calculate_price(shared_price[0], shared_price[1], shared_price[2], dividend, risk_free_rate, dt);
}
