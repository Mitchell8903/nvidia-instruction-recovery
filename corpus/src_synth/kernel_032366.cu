// task: Calculate supplier payment terms compliance (float, on-time payment rate, reduction).
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* payments, float* due_dates, float* payment_rates, int* compliance_flags, int num_payments) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_payments) return;

    // Bounds checks
    if (tid < 0 || tid >= num_payments) return;

    __shared__ float shared_payment_rate;
    if (threadIdx.x == 0) {
        shared_payment_rate = payment_rates[tid];
    }
    __syncthreads();

    float payment = payments[tid];
    float due_date = due_dates[tid];
    float current_date = 1.0f; // Assuming current date is always 1 for simplicity

    if (current_date >= due_date) {
        compliance_flags[tid] = 1;
    } else {
        compliance_flags[tid] = 0;
    }

    float payment_rate = shared_payment_rate;
    if (compliance_flags[tid] == 0) {
        float reduction = payment_rate * (due_date - current_date);
        payment -= reduction;
    }

    payments[tid] = payment;
}
