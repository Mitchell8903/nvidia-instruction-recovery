// task: Calculate expected loss for loan portfolio (double, credit score based, vector)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   loans: array of loan amounts (double)
//         credit_scores: array of credit scores (int)
//         num_loans: number of loans in the portfolio (long long)
// bounds: 0 <= i < num_loans for all accesses to loans and credit_scores
// launch: blockDim.x * gridDim.x >= num_loans

__device__ double calculate_loss(double loan, int credit_score) {
    if (credit_score < 300) return loan * 1.5;
    if (credit_score < 600) return loan * 1.2;
    if (credit_score < 700) return loan * 1.0;
    return loan * 0.8;
}

extern "C" __global__ void kernel_entry(double* loans, int* credit_scores, double* expected_loss, long long num_loans) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= num_loans) return;

    double loan = loans[idx];
    int credit_score = credit_scores[idx];
    // WAW race introduced here
    expected_loss[0] = calculate_loss(loan, credit_score);
}
